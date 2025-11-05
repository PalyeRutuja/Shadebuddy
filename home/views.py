import cv2
import numpy as np
import matplotlib.pyplot as plt
from django.shortcuts import render, redirect
from django.http import JsonResponse
from home.forms import ImageUploadForm
from django.core.files.storage import FileSystemStorage
from sklearn.cluster import KMeans
from PIL import Image
import logging

# Set up logging
logger = logging.getLogger(__name__)

def page1(request):
    """Render the first page."""
    return render(request, 'page1.html')

def page2(request):
    """Render the second page."""
    return render(request, 'page2.html')

def analyze(request):
    """Render the analysis results page."""
    result = request.session.get('result')
    colors = request.session.get('colors', [])
    image_url = request.session.get('image_url')

    # Clear session data
    request.session['result'] = None
    request.session['colors'] = []
    request.session['image_url'] = None

    return render(request, 'analyze.html', {
        'result': result,
        'colors': colors,
        'image_url': image_url
    })

def upload_image(request):
    """Handle image uploads and analyze the image."""
    if request.method == 'POST' and request.FILES.get('image'):
        image = request.FILES['image']
        fs = FileSystemStorage()
        filename = fs.save(image.name, image)
        file_path = fs.url(filename)

        # Analyze the uploaded image
        result, colors = analyze_image(fs.path(filename))

        # Convert colors to standard Python types
        colors = [tuple(map(int, color)) for color in colors]

        # Store results in session
        request.session['result'] = result
        request.session['colors'] = colors
        request.session['image_url'] = file_path

        return redirect('display_results')  # Redirect to results page

    form = ImageUploadForm()
    return render(request, 'page2.html', {
        'form': form,
        'image_url': None
    })

def display_results(request):
    """Display the analysis results."""
    result = request.session.get('result')
    colors = request.session.get('colors', [])
    image_url = request.session.get('image_url')

    # Clear session data
    request.session['result'] = None
    request.session['colors'] = []
    request.session['image_url'] = None

    return render(request, 'results.html', {
        'result': result,
        'colors': colors,
        'image_url': image_url
    })

def analyze_image(image_path):
    """Analyze the image to detect faces and extract skin tone colors."""
    try:
        # Load the image and convert it to RGB
        image = Image.open(image_path).convert('RGB')
        image_cv = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)

        # Load pre-trained face detection model
        face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

        # Detect faces in the image
        gray = cv2.cvtColor(image_cv, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)

        if len(faces) == 0:
            return "No faces detected in the image.", []

        skin_tone_colors = []

        for (x, y, w, h) in faces:
            face_region = image_cv[y:y+h, x:x+w]
            colors = get_most_used_colors(face_region, num_colors=5)
            avg_color = tuple(np.mean(colors, axis=0).astype(int))

            skin_tone_colors.append(avg_color)

        if skin_tone_colors:
            return "Image processed successfully!", skin_tone_colors
        else:
            return "No skin tones found in the image.", []

    except Exception as e:
        logger.error(f"Error processing image: {e}")
        return f"Error processing image: {e}", []

def get_most_used_colors(image, num_colors=5):
    """Get the most used colors in the image using KMeans clustering."""
    pixels = image.reshape(-1, 3)
    kmeans = KMeans(n_clusters=num_colors, random_state=42)
    kmeans.fit(pixels)
    return [tuple(map(int, center)) for center in kmeans.cluster_centers_]

def rgb_to_hsl(rgb):
    """Convert RGB to HSL."""
    r, g, b = rgb
    r, g, b = r / 255.0, g / 255.0, b / 255.0
    mx = max(r, g, b)
    mn = min(r, g, b)
    diff = mx - mn

    # Calculate Lightness
    l = (mx + mn) / 2

    # Calculate Saturation
    if diff == 0:
        s = 0
        h = 0  # achromatic
    else:
        s = diff / (1 - abs(2 * l - 1))
        if mx == r:
            h = (60 * ((g - b) / diff) + 360) % 360
        elif mx == g:
            h = (60 * ((b - r) / diff) + 120) % 360
        else:
            h = (60 * ((r - g) / diff) + 240) % 360

    return (h, s, l)

def hsl_to_rgb(hsl):
    """Convert HSL to RGB."""
    h, s, l = hsl
    if s == 0:
        r = g = b = int(l * 255)
    else:
        def hue_to_rgb(p, q, t):
            if t < 0:
                t += 1
            if t > 1:
                t -= 1
            if t < 1 / 6:
                return p + (q - p) * 6 * t
            if t < 1 / 2:
                return q
            if t < 2 / 3:
                return p + (q - p) * (2 / 3 - t) * 6
            return p

        q = l * (1 + s) if l < 0.5 else l + s - l * s
        p = 2 * l - q

        r = int(hue_to_rgb(p, q, h / 360) * 255)
        g = int(hue_to_rgb(p, q, (h / 360) + (1 / 3)) * 255)
        b = int(hue_to_rgb(p, q, (h / 360) + (2 / 3)) * 255)

    return (r, g, b)

def calculate_color_shades(rgb):
    """Calculate complementary and analogous colors for a given RGB value."""
    r, g, b = rgb
    comp = (255 - r, 255 - g, 255 - b)

    h, s, l = rgb_to_hsl(rgb)

    # Analogous colors
    analogous1_h = (h + 30) % 360
    analogous2_h = (h - 30) % 360
    analogous1 = hsl_to_rgb((analogous1_h, s, l))
    analogous2 = hsl_to_rgb((analogous2_h, s, l))

    # Triadic colors
    triadic1_h = (h + 120) % 360
    triadic2_h = (h - 120) % 360
    triadic1 = hsl_to_rgb((triadic1_h, s, l))
    triadic2 = hsl_to_rgb((triadic2_h, s, l))

    return {
        'complementary': comp,
        'analogous': (analogous1, analogous2),
        'triadic': (triadic1, triadic2)
    }

def visualize_colors(base_rgb, shades):
    """Visualize color shades based on the base RGB color."""
    colors = [list(base_rgb)] + [list(shade) for shade in shades]
    labels = ['Base', 'Complementary', 'Analogous 1', 'Analogous 2', 'Triadic 1', 'Triadic 2']
    
    plt.figure(figsize=(10, 5))
    for i, color in enumerate(colors):
        plt.fill_between([i, i + 1], 0, 1, color=np.array(color) / 255.0)
    
    plt.xlim(0, len(colors))
    plt.xticks(np.arange(1, len(colors) + 1), labels)
    plt.title("Color Shades")
    plt.show()

