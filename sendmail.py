"""
Email Notification Module for Sound Alerts.
Sends email notifications when alarm sounds are detected.

Supports multiple backends:
1. SMTP (Gmail, Outlook, custom SMTP servers)
2. Gmail API (OAuth2)

Usage:
    # Configure via environment variables or .env file
    # Then use:
    from sendmail import send_alert
    send_alert("dog", 0.95, "sounds/detection_001.wav")
"""

import os
import sys
import smtplib
import ssl
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from email.mime.base import MIMEBase
from email import encoders
from pathlib import Path
from typing import Optional, List
from dataclasses import dataclass, field
from datetime import datetime

from logger_config import setup_logging, get_logger, log_exceptions


# ============================================================================
# Configuration
# ============================================================================

@dataclass
class EmailConfig:
    """Email configuration loaded from environment variables."""
    
    # SMTP settings
    smtp_server: str = ""
    smtp_port: int = 587
    smtp_username: str = ""
    smtp_password: str = ""
    use_tls: bool = True
    
    # Email addresses
    sender_email: str = ""
    recipient_emails: List[str] = field(default_factory=list)
    
    # App settings
    enabled: bool = False
    include_audio: bool = False
    
    @classmethod
    def from_env(cls) -> 'EmailConfig':
        """Load configuration from environment variables."""
        recipients = os.getenv('ALERT_RECIPIENTS', '')
        recipient_list = [e.strip() for e in recipients.split(',') if e.strip()]
        
        return cls(
            smtp_server=os.getenv('SMTP_SERVER', 'smtp.gmail.com'),
            smtp_port=int(os.getenv('SMTP_PORT', '587')),
            smtp_username=os.getenv('SMTP_USERNAME', ''),
            smtp_password=os.getenv('SMTP_PASSWORD', ''),
            use_tls=os.getenv('SMTP_USE_TLS', 'true').lower() == 'true',
            sender_email=os.getenv('SENDER_EMAIL', ''),
            recipient_emails=recipient_list,
            enabled=os.getenv('EMAIL_ALERTS_ENABLED', 'false').lower() == 'true',
            include_audio=os.getenv('EMAIL_INCLUDE_AUDIO', 'false').lower() == 'true'
        )
    
    def is_valid(self) -> bool:
        """Check if configuration is complete and valid."""
        return all([
            self.smtp_server,
            self.smtp_username,
            self.smtp_password,
            self.sender_email,
            self.recipient_emails
        ])


# Try to load .env file if python-dotenv is available
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

# Load configuration
CONFIG = EmailConfig.from_env()

# Initialize logging
setup_logging()
logger = get_logger(__name__)


# ============================================================================
# Email Sending
# ============================================================================

def create_alert_message(
    sound_category: str,
    confidence: float,
    audio_file: Optional[str] = None,
    detection_time: Optional[datetime] = None
) -> MIMEMultipart:
    """
    Create an alert email message.
    
    Args:
        sound_category: Detected sound category
        confidence: Model confidence (0-1)
        audio_file: Optional path to audio file to attach
        detection_time: Time of detection (defaults to now)
    
    Returns:
        MIMEMultipart email message
    """
    if detection_time is None:
        detection_time = datetime.now()
    
    msg = MIMEMultipart('alternative')
    msg['Subject'] = f"🚨 Sound Alert: {sound_category.upper()} Detected"
    msg['From'] = CONFIG.sender_email
    msg['To'] = ', '.join(CONFIG.recipient_emails)
    
    # Plain text version
    text_content = f"""
Sound Alert Notification
========================

A sound has been detected that matches an alarm category.

Details:
- Sound Type: {sound_category}
- Confidence: {confidence:.1%}
- Detection Time: {detection_time.strftime('%Y-%m-%d %H:%M:%S')}
- Audio File: {audio_file or 'N/A'}

This is an automated message from the Audio Capture System.
"""
    
    # HTML version
    html_content = f"""
<!DOCTYPE html>
<html>
<head>
    <style>
        body {{ font-family: Arial, sans-serif; line-height: 1.6; color: #333; }}
        .container {{ max-width: 600px; margin: 0 auto; padding: 20px; }}
        .header {{ background: #dc3545; color: white; padding: 20px; border-radius: 8px 8px 0 0; }}
        .content {{ background: #f8f9fa; padding: 20px; border-radius: 0 0 8px 8px; }}
        .alert-type {{ font-size: 24px; font-weight: bold; margin-bottom: 10px; }}
        .details {{ background: white; padding: 15px; border-radius: 4px; margin-top: 15px; }}
        .detail-row {{ display: flex; justify-content: space-between; padding: 8px 0; border-bottom: 1px solid #eee; }}
        .label {{ font-weight: bold; color: #666; }}
        .value {{ color: #333; }}
        .confidence {{ font-size: 20px; font-weight: bold; color: #28a745; }}
        .footer {{ margin-top: 20px; font-size: 12px; color: #999; text-align: center; }}
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <div class="alert-type">🚨 Sound Alert</div>
            <div>{sound_category.upper()} Detected</div>
        </div>
        <div class="content">
            <p>A sound matching an alarm category has been detected.</p>
            <div class="details">
                <div class="detail-row">
                    <span class="label">Sound Type:</span>
                    <span class="value">{sound_category}</span>
                </div>
                <div class="detail-row">
                    <span class="label">Confidence:</span>
                    <span class="value confidence">{confidence:.1%}</span>
                </div>
                <div class="detail-row">
                    <span class="label">Detection Time:</span>
                    <span class="value">{detection_time.strftime('%Y-%m-%d %H:%M:%S')}</span>
                </div>
                <div class="detail-row">
                    <span class="label">Audio File:</span>
                    <span class="value">{audio_file or 'N/A'}</span>
                </div>
            </div>
        </div>
        <div class="footer">
            This is an automated message from the Audio Capture System.
        </div>
    </div>
</body>
</html>
"""
    
    msg.attach(MIMEText(text_content, 'plain'))
    msg.attach(MIMEText(html_content, 'html'))
    
    # Attach audio file if requested and available
    if CONFIG.include_audio and audio_file:
        audio_path = Path(audio_file)
        if audio_path.exists():
            try:
                with open(audio_path, 'rb') as f:
                    audio_attachment = MIMEBase('audio', 'wav')
                    audio_attachment.set_payload(f.read())
                    encoders.encode_base64(audio_attachment)
                    audio_attachment.add_header(
                        'Content-Disposition',
                        f'attachment; filename="{audio_path.name}"'
                    )
                    msg.attach(audio_attachment)
                    logger.debug(f"Attached audio file: {audio_path.name}")
            except Exception as e:
                logger.warning(f"Failed to attach audio file: {e}")
    
    return msg


@log_exceptions(reraise=False)
def send_email(message: MIMEMultipart) -> bool:
    """
    Send an email via SMTP.
    
    Args:
        message: Email message to send
    
    Returns:
        True if sent successfully, False otherwise
    """
    if not CONFIG.is_valid():
        logger.error("Email configuration is incomplete. Check environment variables.")
        return False
    
    try:
        # Create secure connection
        context = ssl.create_default_context()
        
        with smtplib.SMTP(CONFIG.smtp_server, CONFIG.smtp_port) as server:
            if CONFIG.use_tls:
                server.starttls(context=context)
            
            server.login(CONFIG.smtp_username, CONFIG.smtp_password)
            server.send_message(message)
        
        logger.info(f"Alert email sent to {len(CONFIG.recipient_emails)} recipient(s)")
        return True
        
    except smtplib.SMTPAuthenticationError:
        logger.error("SMTP authentication failed. Check username and password.")
        logger.error("For Gmail, you may need an App Password: https://support.google.com/accounts/answer/185833")
        return False
    except smtplib.SMTPException as e:
        logger.error(f"SMTP error: {e}")
        return False
    except Exception as e:
        logger.error(f"Failed to send email: {e}")
        return False


def send_alert(
    sound_category: str,
    confidence: float,
    audio_file: Optional[str] = None
) -> bool:
    """
    Send an alert email for a detected sound.
    
    This is the main interface for the alert system.
    
    Args:
        sound_category: Detected sound category name
        confidence: Model confidence score (0-1)
        audio_file: Optional path to the audio file
    
    Returns:
        True if alert was sent (or alerts disabled), False on error
    """
    if not CONFIG.enabled:
        logger.debug("Email alerts are disabled")
        return True
    
    if not CONFIG.is_valid():
        logger.warning("Email alerts enabled but configuration is incomplete")
        logger.warning("Set environment variables: SMTP_USERNAME, SMTP_PASSWORD, SENDER_EMAIL, ALERT_RECIPIENTS")
        return False
    
    logger.info(f"Sending alert for '{sound_category}' (confidence: {confidence:.1%})")
    
    message = create_alert_message(
        sound_category=sound_category,
        confidence=confidence,
        audio_file=audio_file
    )
    
    return send_email(message)


# ============================================================================
# Configuration Helpers
# ============================================================================

def print_config_status():
    """Print current email configuration status."""
    print("\nEmail Alert Configuration")
    print("=" * 40)
    print(f"Enabled: {CONFIG.enabled}")
    print(f"SMTP Server: {CONFIG.smtp_server}:{CONFIG.smtp_port}")
    print(f"Username: {'***' if CONFIG.smtp_username else '(not set)'}")
    print(f"Password: {'***' if CONFIG.smtp_password else '(not set)'}")
    print(f"Sender: {CONFIG.sender_email or '(not set)'}")
    print(f"Recipients: {CONFIG.recipient_emails or '(not set)'}")
    print(f"Include Audio: {CONFIG.include_audio}")
    print(f"Configuration Valid: {CONFIG.is_valid()}")
    print()


def create_env_template():
    """Create a template .env file."""
    template = """# Email Alert Configuration
# Copy this to .env and fill in your values

# Enable/disable email alerts
EMAIL_ALERTS_ENABLED=false

# SMTP Server Settings (Gmail example)
SMTP_SERVER=smtp.gmail.com
SMTP_PORT=587
SMTP_USE_TLS=true

# Authentication
# For Gmail, use an App Password: https://support.google.com/accounts/answer/185833
SMTP_USERNAME=your.email@gmail.com
SMTP_PASSWORD=your-app-password

# Email Addresses
SENDER_EMAIL=your.email@gmail.com
ALERT_RECIPIENTS=recipient1@example.com,recipient2@example.com

# Optional: Attach audio file to email
EMAIL_INCLUDE_AUDIO=false
"""
    
    env_path = Path(".env.example")
    with open(env_path, 'w') as f:
        f.write(template)
    
    print(f"Created template: {env_path}")
    print("Copy to .env and fill in your values.")


# ============================================================================
# Main
# ============================================================================

def main():
    """Command-line interface for testing email alerts."""
    import argparse
    
    parser = argparse.ArgumentParser(
        description='Email Alert System for Audio Capture',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    parser.add_argument(
        '--status',
        action='store_true',
        help='Show current configuration status'
    )
    
    parser.add_argument(
        '--create-template',
        action='store_true',
        help='Create a template .env.example file'
    )
    
    parser.add_argument(
        '--test',
        action='store_true',
        help='Send a test alert email'
    )
    
    parser.add_argument(
        '--category',
        type=str,
        default='test_sound',
        help='Sound category for test alert'
    )
    
    args = parser.parse_args()
    
    if args.status:
        print_config_status()
        
    elif args.create_template:
        create_env_template()
        
    elif args.test:
        print("Sending test alert...")
        
        # Temporarily enable for test
        original_enabled = CONFIG.enabled
        CONFIG.enabled = True
        
        success = send_alert(
            sound_category=args.category,
            confidence=0.95,
            audio_file=None
        )
        
        CONFIG.enabled = original_enabled
        
        if success:
            print("✓ Test alert sent successfully!")
        else:
            print("✗ Failed to send test alert. Check logs for details.")
            sys.exit(1)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
