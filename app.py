# app.py
import os
from flask import Flask, render_template, Response, request, redirect, url_for, send_file, flash
from werkzeug.utils import secure_filename
from realtime_drowsiness import gen_frames, process_video_file

# ------------------------------
# Flask Configuration
# ------------------------------
app = Flask(__name__)
app.secret_key = "supersecretkey"

# Allow large uploads (2 GB)
app.config['MAX_CONTENT_LENGTH'] = 2 * 1024 * 1024 * 1024  # 2 GB limit
app.config['UPLOAD_FOLDER'] = os.path.join("static", "uploads")
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

ALLOWED_EXTENSIONS = {'mp4', 'avi', 'mov', 'mkv'}

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

# ------------------------------
# Routes
# ------------------------------

# Home page
@app.route('/')
def index():
    return render_template('index.html')

# Live camera feed (multipart stream)
@app.route('/video_feed')
def video_feed():
    return Response(gen_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

# Upload page (for video analysis)
@app.route('/upload', methods=['POST'])
def upload():
    if 'video' not in request.files:
        flash("No video file part.")
        return redirect(url_for('index'))

    f = request.files['video']
    if f.filename == '':
        flash("No file selected.")
        return redirect(url_for('index'))

    if not allowed_file(f.filename):
        flash("Unsupported file type. Please upload .mp4, .avi, .mov, or .mkv files.")
        return redirect(url_for('index'))

    filename = secure_filename(f.filename)
    save_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    f.save(save_path)
    print(f"[INFO] Uploaded video saved to: {save_path}")

    # Process uploaded video (returns summary + annotated video)
    summary = process_video_file(save_path, out_dir=app.config['UPLOAD_FOLDER'])

    if not summary or 'annotated_video' not in summary:
        flash("Error processing the video.")
        return redirect(url_for('index'))

    annotated_rel = os.path.relpath(summary['annotated_video'], start='static')
    return render_template(
        'result.html',
        summary=summary,
        annotated_url=url_for('static', filename=annotated_rel)
    )

# Download annotated video file
@app.route('/download/<path:filename>')
def download_file(filename):
    path = os.path.join('static', filename)
    if os.path.exists(path):
        return send_file(path, as_attachment=True)
    else:
        return "File not found", 404

# ------------------------------
# Run the Flask App
# ------------------------------
if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)
