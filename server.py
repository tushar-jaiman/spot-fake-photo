import os
import sys
import base64
import json
import subprocess
from http.server import SimpleHTTPRequestHandler, HTTPServer
from urllib.parse import urlparse, parse_qs

class CustomHandler(SimpleHTTPRequestHandler):
    def do_POST(self):
        parsed_url = urlparse(self.path)
        if parsed_url.path == '/upload':
            # Read POST body
            content_length = int(self.headers['Content-Length'])
            post_data = self.rfile.read(content_length)
            
            # Parse parameters
            query_params = parse_qs(parsed_url.query)
            label = query_params.get('label', ['real'])[0]
            
            try:
                # Decode JSON payload
                payload = json.loads(post_data.decode('utf-8'))
                data_url = payload['image']
                
                header, encoded = data_url.split(",", 1)
                image_data = base64.b64decode(encoded)
                
                # Generate unique filename
                import time
                filename = f"webcam_{int(time.time())}.jpg"
                target_dir = os.path.join("dataset", label)
                os.makedirs(target_dir, exist_ok=True)
                target_path = os.path.join(target_dir, filename)
                
                with open(target_path, "wb") as f:
                    f.write(image_data)
                
                print(f"Saved webcam capture to {target_path}")
                
                # Trigger training in background with OpenBLAS thread limit
                env = os.environ.copy()
                env["OPENBLAS_NUM_THREADS"] = "1"
                
                python_bin = os.path.join(".venv", "Scripts", "python")
                if not os.path.exists(python_bin):
                    python_bin = "python"
                
                result = subprocess.run([python_bin, "train.py"], env=env, capture_output=True, text=True)
                print(result.stdout)
                if result.stderr:
                    print(result.stderr)
                
                # Read new model.json to return to client
                with open("model.json", "r") as f:
                    model_data = json.load(f)
                
                self.send_response(200)
                self.send_header('Content-Type', 'application/json')
                self.end_headers()
                response = {
                    "status": "success",
                    "message": f"Saved and retrained successfully! CV Accuracy: {model_data.get('cv_accuracy', 0.0):.1%}",
                    "model": model_data
                }
                self.wfile.write(json.dumps(response).encode('utf-8'))
                
            except Exception as e:
                self.send_response(500)
                self.send_header('Content-Type', 'application/json')
                self.end_headers()
                self.wfile.write(json.dumps({"status": "error", "message": str(e)}).encode('utf-8'))
        else:
            self.send_response(404)
            self.end_headers()

def run(port=8000):
    server_address = ('', port)
    httpd = HTTPServer(server_address, CustomHandler)
    print(f"Custom server running on port {port}")
    httpd.serve_forever()

if __name__ == '__main__':
    run()
