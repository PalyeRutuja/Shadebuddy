from django.contrib import admin
from django.urls import path
from home import views

urlpatterns = [
    path('', views.page1 , name='home'),
    path('askshadebuddy/', views.page2),
    path('upload/', views.upload_image, name='upload_image'),
    path('analyze/', views.analyze, name='analyze'),
    path('askshadebuddy/page1.html', views.page1),
    path('display_results/', views.display_results, name='display_results'),  
]
