from django.urls import path
from .views import TestView, ChartSchemaView, UploadChartView, ChartsView


urlpatterns = [
    #### #! DO NOT MODIFY THIS CODE #! ####

    path("test-view/", TestView.as_view(), name="test-view"),

    #### #! END OF DO NOT MODIFY THIS CODE #! ####

    # Create your urls here.
    path("chart-schema/", ChartSchemaView.as_view(), name="chart-schema"),
    path("upload-chart/", UploadChartView.as_view(), name="upload-chart"),
    path("charts/", ChartsView.as_view(), name="charts"),
]