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
