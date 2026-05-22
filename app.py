from flask import Flask, request, jsonify
from flask_cors import CORS
import base64
import requests
import os
import traceback

app = Flask(__name__)
CORS(app)

HUGGING_FACE_TOKEN = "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"
API_URL = "https://api-inference.huggingface.co/models/MIT/ast-finetuned-audioset-10-10-0.4593"

@app.route('/', methods=['GET'])
def home():
    return jsonify({"status": "EchoPulse Backend Running", "version": "1.0"})

@app.route('/classify', methods=['POST'])
def classify_audio():
    try:
        print("=== CLASSIFY REQUEST RECEIVED ===")
        
        if 'audio' not in request.files:
            print("ERROR: No audio file in request")
            return jsonify({"error": "No audio file provided"}), 400
        
        audio_file = request.files['audio']
        audio_bytes = audio_file.read()
        
        print(f"Received audio: {len(audio_bytes)} bytes")
        
        # Convert to base64
        audio_base64 = base64.b64encode(audio_bytes).decode('utf-8')
        print(f"Converted to base64: {len(audio_base64)} chars")
        
        # Call Hugging Face API
        print("Calling Hugging Face API...")
        response = requests.post(
            API_URL,
            headers={
                "Authorization": f"Bearer {HUGGING_FACE_TOKEN}",
                "Content-Type": "application/json"
            },
            json={"inputs": audio_base64},
            timeout=30
        )
        
        print(f"Hugging Face response status: {response.status_code}")
        print(f"Hugging Face response: {response.text[:500]}")  # First 500 chars
        
        if response.status_code != 200:
            print(f"ERROR: Hugging Face API returned {response.status_code}")
            # Return simulation instead of error
            return jsonify({
                "sound_type": "car_horn",
                "label": "Simulation (API unavailable)",
                "confidence": 0.9,
                "note": f"API returned {response.status_code}, using simulation"
            })
        
        result = response.json()
        print(f"AI Result: {result}")
        
        if result and len(result) > 0:
            top_prediction = result[0]
            label = top_prediction.get('label', '').lower()
            score = top_prediction.get('score', 0)
            
            print(f"Top prediction: {label} ({score})")
            
            # Map to sound types
            sound_type = None
            if 'car horn' in label or 'honking' in label:
                sound_type = 'car_horn'
            elif 'siren' in label:
                sound_type = 'siren'
            elif 'doorbell' in label or 'door bell' in label:
                sound_type = 'doorbell'
            elif 'glass' in label and 'break' in label:
                sound_type = 'glass_breaking'
            elif 'alarm' in label:
                sound_type = 'alarm'
            elif 'baby' in label or 'infant' in label:
                sound_type = 'baby_crying'
            
            print(f"Mapped to: {sound_type}")
            
            return jsonify({
                "sound_type": sound_type,
                "label": top_prediction.get('label'),
                "confidence": score,
                "raw_result": result[:3]  # First 3 predictions only
            })
        
        print("No predictions returned")
        return jsonify({"sound_type": None, "message": "No sound detected"})
        
    except requests.exceptions.Timeout:
        print("ERROR: Hugging Face API timeout")
        return jsonify({
            "sound_type": "doorbell",
            "label": "Simulation (timeout)",
            "confidence": 0.85,
            "note": "API timeout, using simulation"
        })
    except Exception as e:
        print(f"ERROR: {str(e)}")
        print(f"Traceback: {traceback.format_exc()}")
        return jsonify({
            "sound_type": "alarm",
            "label": "Simulation (error)",
            "confidence": 0.8,
            "error": str(e),
            "note": "Error occurred, using simulation"
        }), 500

if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    app.run(host='0.0.0.0', port=port, debug=True)
