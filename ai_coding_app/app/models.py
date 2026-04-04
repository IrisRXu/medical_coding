from django.db import models

#### #! DO NOT MODIFY THIS CODE #! ####

class TestModel(models.Model):
    """
    This is a test model for the app. An example record has been created in the native SQLite database.

    Attributes:
        field1 (str): A string field
        field2 (int): An integer field
    """

    field1 = models.CharField(max_length=100)
    field2 = models.IntegerField()

    def __str__(self) -> str:
        f"""
        Return the string representation of the model instance.

        :return: The string representation of the model instance.
        :rtype: str
        """
        return self.field1
    
    def to_dict(self) -> dict:
        f"""
        Convert the model instance to a dictionary for JSON serialization.

        :return: The dictionary representation of the model instance.
        :rtype: dict
        """
        return {
            'id': self.id,
            'field1': self.field1,
            'field2': self.field2,
        }
    
#### #! END OF DO NOT MODIFY THIS CODE #! ####

# Create your models here.
class Chart(models.Model):
    """
    Represents a patient visit/case.

    Attributes:
        case_id (str): Unique case identifier (e.g. 'case12')
        created_at (datetime): Timestamp when the record was created
    """

    case_id = models.CharField(max_length=100, unique=True)
    created_at = models.DateTimeField(auto_now_add=True)

    def __str__(self):
        return self.case_id

    def to_dict(self):
        return {
            'id': self.id,      
            'case_id': self.case_id,
            'created_at': self.created_at.isoformat(),
        }


class ChartNote(models.Model):
    """
    Represents a single section/note within a chart.

    Attributes:
        chart (Chart): FK to the parent Chart
        note_id (str): Unique note identifier (e.g. 'note-hpi-case12')
        title (str): Section title (e.g. 'HPI', 'ASSESSMENT')
        content (str): Full text content of the note
    """

    chart = models.ForeignKey(Chart, on_delete=models.CASCADE, related_name='notes')
    note_id = models.CharField(max_length=100, unique=True)
    title = models.CharField(max_length=100)
    content = models.TextField()

    def __str__(self):
        return f"{self.title} ({self.note_id})"

    def to_dict(self):
        return {
            'id': self.id,
            'chart_id': self.chart.id,
            'note_id': self.note_id,
            'title': self.title,
            'content': self.content,
        }


class ICD10Code(models.Model):
    """
    Lookup table for ICD-10 G codes.

    Attributes:
        icd_code (str): ICD-10 code string (e.g. 'G40.309'), primary identifier.
        short_description (str): Brief label for the code.
        long_description (str): Full clinical description used for retrieval.
        cluster (str): Chroma collection name this code belongs to (e.g. 'g40_g47').
    """

    icd_code = models.CharField(max_length=20, unique=True)
    short_description = models.CharField(max_length=255)
    long_description = models.TextField()
    cluster = models.CharField(max_length=20)

    def __str__(self):
        return f"{self.icd_code}: {self.short_description}"

    def to_dict(self):
        return {
            'icd_code': self.icd_code,
            'short_description': self.short_description,
            'long_description': self.long_description,
            'cluster': self.cluster,
        }


class NoteCodeAssignment(models.Model):
    """
    Assignment of a single ICD-10 code to a chart note.

    Captures the many-to-many relationship between ChartNote and ICD10Code,
    along with the retrieval similarity score, the reranker prompt variant
    used, and the creation timestamp.

    Attributes:
        note (ChartNote): The note that was coded.
        code (ICD10Code): The assigned ICD-10 code.
        score (float): Similarity score from retrieval (lower = better for L2;
                       higher = better for BM25). Null if code came from prefix expansion.
        prompt_variant (str): Reranker prompt used ('zero_shot', 'one_shot', 'three_shot').
        reasoning (str): LLM justification for the assignment.
        created_at (datetime): Timestamp when the assignment was recorded.
    """

    note = models.ForeignKey(ChartNote, on_delete=models.CASCADE, related_name='code_assignments')
    code = models.ForeignKey(ICD10Code, on_delete=models.CASCADE, related_name='assignments')
    score = models.FloatField(null=True, blank=True)
    prompt_variant = models.CharField(max_length=20)
    reasoning = models.TextField(blank=True)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        unique_together = ('note', 'code', 'prompt_variant')

    def __str__(self):
        return f"{self.note.note_id} → {self.code.icd_code} [{self.prompt_variant}]"

    def to_dict(self):
        return {
            'id': self.id,
            'note_id': self.note.note_id,
            'icd_code': self.code.icd_code,
            'score': self.score,
            'prompt_variant': self.prompt_variant,
            'reasoning': self.reasoning,
            'created_at': self.created_at.isoformat(),
        }
