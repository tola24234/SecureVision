#!/usr/bin/env python3
"""
Generate self-signed SSL certificate for local HTTPS development.

This is needed for getUserMedia() to work over LAN (non-localhost) connections.

Usage:
    python generate_cert.py

Output:
    cert.pem - Certificate file
    key.pem  - Private key file

Then run Flask with:
    python app_https.py
"""

import sys

try:
    from cryptography import x509
    from cryptography.x509.oid import NameOID
    from cryptography.hazmat.primitives import hashes
    from cryptography.hazmat.primitives.asymmetric import rsa
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.backends import default_backend
except ImportError:
    print("ERROR: cryptography package not installed.")
    print("Install it with: pip install cryptography")
    sys.exit(1)

import datetime
import socket


def generate_self_signed_cert():
    """Generate a self-signed certificate for localhost and LAN IP."""
    
    # Get hostname and local IP
    hostname = socket.gethostname()
    try:
        local_ip = socket.gethostbyname(hostname)
    except:
        local_ip = "192.168.1.100"  # Fallback

    print(f"Generating certificate for:")
    print(f"  - localhost")
    print(f"  - 127.0.0.1")
    print(f"  - {hostname}")
    print(f"  - {local_ip}")
    print()

    # Generate private key
    private_key = rsa.generate_private_key(
        public_exponent=65537,
        key_size=2048,
        backend=default_backend()
    )

    # Create subject
    subject = issuer = x509.Name([
        x509.NameAttribute(NameOID.COUNTRY_NAME, "US"),
        x509.NameAttribute(NameOID.STATE_OR_PROVINCE_NAME, "Development"),
        x509.NameAttribute(NameOID.LOCALITY_NAME, "Local"),
        x509.NameAttribute(NameOID.ORGANIZATION_NAME, "SecureVision Dev"),
        x509.NameAttribute(NameOID.COMMON_NAME, "SecureVision Local"),
    ])

    # Create certificate
    cert = (
        x509.CertificateBuilder()
        .subject_name(subject)
        .issuer_name(issuer)
        .public_key(private_key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(datetime.datetime.utcnow())
        .not_valid_after(datetime.datetime.utcnow() + datetime.timedelta(days=365))
        .add_extension(
            x509.SubjectAlternativeName([
                x509.DNSName("localhost"),
                x509.DNSName(hostname),
                x509.IPAddress(ipaddress.IPv4Address("127.0.0.1")),
                x509.IPAddress(ipaddress.IPv4Address(local_ip)),
            ]),
            critical=False,
        )
        .sign(private_key, hashes.SHA256(), default_backend())
    )

    # Write certificate
    with open("cert.pem", "wb") as f:
        f.write(cert.public_bytes(serialization.Encoding.PEM))
    
    # Write private key
    with open("key.pem", "wb") as f:
        f.write(private_key.private_bytes(
            encoding=serialization.Encoding.PEM,
            format=serialization.PrivateFormat.TraditionalOpenSSL,
            encryption_algorithm=serialization.NoEncryption()
        ))

    print("✓ Certificate generated successfully!")
    print()
    print("Files created:")
    print("  - cert.pem (certificate)")
    print("  - key.pem (private key)")
    print()
    print("Next steps:")
    print("  1. Run: python app_https.py")
    print("  2. Access via: https://localhost:5000 or https://" + local_ip + ":5000")
    print("  3. Trust the certificate:")
    print("     - Windows: Double-click cert.pem → Install → Trusted Root")
    print("     - Android: Settings → Security → Install from storage")
    print()
    print("⚠ WARNING: This is a development certificate only!")
    print("   Do NOT use in production. Use Render's auto-HTTPS instead.")


if __name__ == "__main__":
    import ipaddress
    generate_self_signed_cert()
