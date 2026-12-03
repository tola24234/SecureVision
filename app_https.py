"""
app_https.py — Flask application with HTTPS support for local development

This allows getUserMedia() to work over LAN connections (same Wi-Fi).

Prerequisites:
    1. Generate certificate: python generate_cert.py
    2. Trust certificate on your devices

Usage:
    python app_https.py

Then access via:
    https://localhost:5000
    https://192.168.x.x:5000  (your LAN IP)

For production deployment (Render), use regular app.py.
Render provides HTTPS automatically.
"""

import os
import ssl
from pathlib import Path

# Import the main Flask app
from app import app

if __name__ == "__main__":
    cert_file = Path("cert.pem")
    key_file = Path("key.pem")

    if not cert_file.exists() or not key_file.exists():
        print("ERROR: Certificate files not found.")
        print()
        print("Please generate certificates first:")
        print("  python generate_cert.py")
        print()
        exit(1)

    # Create SSL context
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.load_cert_chain(str(cert_file), str(key_file))

    print("=" * 70)
    print("SecureVision — HTTPS Development Server")
    print("=" * 70)
    print()
    print("Server starting with HTTPS enabled...")
    print()
    print("Access URLs:")
    print("  • https://localhost:5000")
    print("  • https://127.0.0.1:5000")
    print()
    
    # Try to get LAN IP
    try:
        import socket
        hostname = socket.gethostname()
        local_ip = socket.gethostbyname(hostname)
        print(f"  • https://{local_ip}:5000  (LAN access)")
    except:
        pass
    
    print()
    print("⚠ IMPORTANT:")
    print("  1. Trust the certificate on each device before accessing")
    print("  2. Windows: Double-click cert.pem → Install → Trusted Root")
    print("  3. Android: Settings → Security → Install from storage")
    print()
    print("  Browser camera will work after trusting the certificate.")
    print()
    print("Press Ctrl+C to stop the server")
    print("=" * 70)
    print()

    # Run Flask with HTTPS
    app.run(
        host="0.0.0.0",  # Listen on all interfaces
        port=5000,
        ssl_context=context,
        debug=True,
        threaded=True
    )
