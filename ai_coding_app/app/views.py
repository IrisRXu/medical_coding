from django.shortcuts import render
from rest_framework.views import APIView
from rest_framework.response import Response
from rest_framework.request import Request
from rest_framework import status
from .models import TestModel, Chart, ChartNote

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
