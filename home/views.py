import cv2
import numpy as np
from django.shortcuts import render, redirect
from django.core.files.storage import FileSystemStorage
from home.forms import ImageUploadForm
from sklearn.cluster import KMeans
from PIL import Image
import logging

logger = logging.getLogger(__name__)

def page1(request):
    return render(request, 'page1.html')

def page2(request):
    return render(request, 'page2.html')

def upload_image(request):
    if request.method == 'POST' and request.FILES.get('image'):
        image = request.FILES['image']
        fs = FileSystemStorage()
        filename = fs.save(image.name, image)
        file_path = fs.url(filename)

        # Analyze uploaded image
        result, final_colors = analyze(fs.path(filename))

        request.session['result'] = result
        request.session['colors'] = final_colors
        request.session['image_url'] = file_path

        return redirect('display_results')

    form = ImageUploadForm()
    return render(request, 'page2.html', {'form': form})

def display_results(request):
    result = request.session.get('result')
    colors = request.session.get('colors', [])
    image_url = request.session.get('image_url')

    request.session['result'] = None
    request.session['colors'] = []
    request.session['image_url'] = None

    return render(request, 'results.html', {
        'result': result,
        'colors': colors,
        'image_url': image_url
    })


# ---------------- IMAGE PROCESSING ---------------- #

def extract_skin_region(image):
    img_ycrcb = cv2.cvtColor(image, cv2.COLOR_BGR2YCrCb)
    lower = np.array([0, 135, 85], dtype=np.uint8)
    upper = np.array([255, 180, 135], dtype=np.uint8)
    mask = cv2.inRange(img_ycrcb, lower, upper)
    return cv2.bitwise_and(image, image, mask=mask)


def get_dominant_color(image, num_colors=3):
    pixels = image.reshape(-1, 3)
    pixels = pixels[np.any(pixels != [0, 0, 0], axis=1)]  # remove black pixels (non-skin)
    if len(pixels) == 0:
        return (180, 140, 120)  # fallback common tone

    kmeans = KMeans(n_clusters=num_colors, random_state=42)
    kmeans.fit(pixels)
    return tuple(map(int, kmeans.cluster_centers_[0]))


def rgb_to_hsl(rgb):
    r, g, b = [x / 255 for x in rgb]
    mx, mn = max(r,g,b), min(r,g,b)
    diff = mx - mn
    l = (mx + mn) / 2
    if diff == 0:
        return (0, 0, l)
    s = diff / (1 - abs(2*l - 1))
    if mx == r: h = (60 * (((g - b) / diff) % 6))
    elif mx == g: h = (60 * (((b - r) / diff) + 2))
    else: h = (60 * (((r - g) / diff) + 4))
    return (h, s, l)

def hsl_to_rgb(h, s, l):
    c = (1 - abs(2*l - 1)) * s
    x = c * (1 - abs((h/60) % 2 - 1))
    m = l - c/2

    if h < 60: rp, gp, bp = c, x, 0
    elif h < 120: rp, gp, bp = x, c, 0
    elif h < 180: rp, gp, bp = 0, c, x
    elif h < 240: rp, gp, bp = 0, x, c
    elif h < 300: rp, gp, bp = x, 0, c
    else: rp, gp, bp = c, 0, x

    return (int((rp+m)*255), int((gp+m)*255), int((bp+m)*255))


def calculate_color_palette(color):
    h, s, l = rgb_to_hsl(color)

    complementary = hsl_to_rgb((h+180)%360, s, l)
    analogous1 = hsl_to_rgb((h+30)%360, s, l)
    analogous2 = hsl_to_rgb((h-30)%360, s, l)
    triadic1 = hsl_to_rgb((h+120)%360, s, l)
    triadic2 = hsl_to_rgb((h-120)%360, s, l)

    return [color, complementary, analogous1, analogous2, triadic1, triadic2]


    
def analyze(image_path):
    try:
        image = np.array(Image.open(image_path).convert('RGB'))
        image_cv = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

        # Detect face
        face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
        gray = cv2.cvtColor(image_cv, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)

        if len(faces) == 0:
            return "Face not detected. Try another photo.", []

        # Take the first detected face
        x, y, w, h = faces[0]

        # Focus ONLY on the upper cheek region (best for undertone)
        cheek_region = image_cv[y + int(h*0.4): y + int(h*0.75), x + int(w*0.25): x + int(w*0.75)]

        # Extract skin mask inside cheek region
        skin = extract_skin_region(cheek_region)

        # Get dominant skin color
        base_color = get_dominant_color(skin)

        # Generate palettes
        palette = calculate_color_palette(base_color)

        return "Here are your best matching colors!", palette

    except Exception as e:
        logger.error(e)
        return "Error analyzing image.", []

