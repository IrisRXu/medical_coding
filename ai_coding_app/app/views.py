from django.shortcuts import render
from rest_framework.views import APIView
from rest_framework.response import Response
from rest_framework.request import Request
from rest_framework import status
from .models import TestModel, Chart, ChartNote, ICD10Code, NoteCodeAssignment
from coding_service import retrieve_candidates, retrieve_candidates_bm25 as retrieve_candidates, expand_candidates_by_prefix, rerank_candidates

#### #! DO NOT MODIFY THIS CODE #! ####

class TestView(APIView):
    """
    This is a test view for the app. It returns a list of all the records in the TestModel.
    """

    def get(self, request: Request) -> Response :
        f"""
        Get all the records from the TestModel and return them as a list of dictionaries.

        :param request: The HTTP request object.

        :return: A JSON response containing the list of records.
        :rtype: Response
        """
        records = TestModel.objects.all()
        return Response([record.to_dict() for record in records], status=status.HTTP_200_OK)

#### #! END OF DO NOT MODIFY THIS CODE #! ####

# Create your views here.

class ChartSchemaView(APIView):
    def get(self, request: Request) -> Response:
        schema = {}
        for model in (Chart, ChartNote):
            fields = {}
            for field in model._meta.get_fields():
                if hasattr(field, 'get_internal_type'):
                    fields[field.name] = field.get_internal_type()
            schema[model.__name__] = fields
        return Response(schema, status=status.HTTP_200_OK)


class UploadChartView(APIView):
    def post(self, request: Request) -> Response:
        data = request.data
        chart, _ = Chart.objects.get_or_create(case_id=data["case_id"])
        for note in data.get("notes", []):
            ChartNote.objects.update_or_create(
                note_id=note["note_id"],
                defaults={
                    "chart": chart,
                    "title": note["title"],
                    "content": note["content"],
                },
            )
        count = ChartNote.objects.count()
        return Response(
            {"message": "Successfully uploaded chart to SQLite database!", "count": count},
            status=status.HTTP_200_OK,
        )


class ChartsView(APIView):
    def get(self, request: Request) -> Response:
        charts = []
        for chart in Chart.objects.prefetch_related("notes").all():
            charts.append({
                **chart.to_dict(),
                "notes": [note.to_dict() for note in chart.notes.all()],
            })
        return Response(charts, status=status.HTTP_200_OK)


class CodeChartView(APIView):
    def post(self, request: Request) -> Response:
        """
        Code all notes in a chart using dense retrieval + prefix expansion + LLM reranking.

        Request body:
            case_id (str): The chart to code.
            prompt_variant (str, optional): "zero_shot" | "one_shot" | "three_shot". Default: "zero_shot".
            k (int, optional): Number of retrieval candidates before prefix expansion. Default: 10.

        Response: list of per-note results, each with note_id, assigned code, reasoning,
                  candidate count, and whether a code was assigned.
        """
        data = request.data
        case_id = data.get("case_id")
        prompt_variant = data.get("prompt_variant", "zero_shot")
        k = int(data.get("k", 10))

        try:
            chart = Chart.objects.prefetch_related("notes").get(case_id=case_id)
        except Chart.DoesNotExist:
            return Response({"error": f"Chart '{case_id}' not found."}, status=status.HTTP_404_NOT_FOUND)

        results = []
        for note in chart.notes.all():
            # Retrieval → prefix expansion → reranking
            candidates = retrieve_candidates(note.content, k=k)
            print(f"retreived candidates {note.note_id}: ")
            print(candidates)
            expanded = expand_candidates_by_prefix(candidates)
            print(f"expanded candidates {note.note_id}: ")
            print(expanded)
            rerank_result = rerank_candidates(note.content, expanded, prompt_variant)

            assigned_code = rerank_result["code"]
            reasoning = rerank_result["reasoning"]

            # Persist assignment
            if assigned_code:
                icd_obj, _ = ICD10Code.objects.get_or_create(
                    icd_code=assigned_code,
                    defaults={
                        "short_description": next(
                            (c["short_description"] for c in expanded if c["icd_code"] == assigned_code), ""
                        ),
                        "long_description": next(
                            (c["long_description"] for c in expanded if c["icd_code"] == assigned_code), ""
                        ),
                        "cluster": next(
                            (c["cluster"] for c in expanded if c["icd_code"] == assigned_code), ""
                        ),
                    },
                )
                # Retrieval score for the assigned code (None if from expansion)
                retrieval_score = next(
                    (c["score"] for c in candidates if c["icd_code"] == assigned_code), None
                )
                NoteCodeAssignment.objects.update_or_create(
                    note=note,
                    code=icd_obj,
                    prompt_variant=prompt_variant,
                    defaults={"score": retrieval_score, "reasoning": reasoning},
                )

            results.append({
                "note_id": note.note_id,
                "title": note.title,
                "assigned_code": assigned_code,
                "reasoning": reasoning,
                "candidates_before_expansion": len(candidates),
                "candidates_after_expansion": len(expanded),
            })

        return Response({"case_id": case_id, "prompt_variant": prompt_variant, "results": results},
                        status=status.HTTP_200_OK)


class CompareRerankerView(APIView):
    def post(self, request: Request) -> Response:
        """
        Run retrieval + prefix expansion once per note, then rerank with all three
        prompt variants. This ensures retrieval is shared across variants so only
        the prompt differs.

        Request body:
            case_id (str): The chart to code.
            k (int, optional): Retrieval candidates before expansion. Default: 10.

        Response: per-note dict with assigned code and reasoning for each variant.
        """
        data = request.data
        case_id = data.get("case_id")
        k = int(data.get("k", 10))

        try:
            chart = Chart.objects.prefetch_related("notes").get(case_id=case_id)
        except Chart.DoesNotExist:
            return Response({"error": f"Chart '{case_id}' not found."}, status=status.HTTP_404_NOT_FOUND)

        variants = ("zero_shot", "one_shot", "three_shot")
        results = []

        for note in chart.notes.all():
            # Single retrieval + expansion pass shared across all variants
            candidates = retrieve_candidates(note.content, k=k)
            expanded = expand_candidates_by_prefix(candidates)

            note_result = {
                "note_id": note.note_id,
                "title": note.title,
                "candidates_before_expansion": len(candidates),
                "candidates_after_expansion": len(expanded),
            }

            for variant in variants:
                rerank_result = rerank_candidates(note.content, expanded, variant)
                assigned_code = rerank_result["code"]
                reasoning = rerank_result["reasoning"]

                note_result[variant] = {"assigned_code": assigned_code, "reasoning": reasoning}

                # Persist each variant's assignment
                if assigned_code:
                    icd_obj, _ = ICD10Code.objects.get_or_create(
                        icd_code=assigned_code,
                        defaults={
                            "short_description": next(
                                (c["short_description"] for c in expanded if c["icd_code"] == assigned_code), ""
                            ),
                            "long_description": next(
                                (c["long_description"] for c in expanded if c["icd_code"] == assigned_code), ""
                            ),
                            "cluster": next(
                                (c["cluster"] for c in expanded if c["icd_code"] == assigned_code), ""
                            ),
                        },
                    )
                    retrieval_score = next(
                        (c["score"] for c in candidates if c["icd_code"] == assigned_code), None
                    )
                    NoteCodeAssignment.objects.update_or_create(
                        note=note,
                        code=icd_obj,
                        prompt_variant=variant,
                        defaults={"score": retrieval_score, "reasoning": reasoning},
                    )

            results.append(note_result)

        return Response({"case_id": case_id, "results": results}, status=status.HTTP_200_OK)
