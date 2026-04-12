"""
Centralized Logging Configuration for the Audio Capture System.
Provides consistent logging across all modules with file and console output.

Usage:
    from logger_config import setup_logging, get_logger
    
    # Call once at application startup
    setup_logging()
    
    # In each module
    logger = get_logger(__name__)
    logger.info("Processing audio file")
"""

import logging
import os
import sys
from datetime import datetime
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Optional
from functools import wraps
import traceback


# ============================================================================
# Configuration
# ============================================================================

LOG_DIR = Path("./logs")
LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)-25s | %(message)s"
LOG_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"
DEFAULT_LOG_LEVEL = logging.INFO

# Log file settings
MAX_LOG_SIZE = 10 * 1024 * 1024  # 10 MB
BACKUP_COUNT = 5

# Flag to track if logging has been initialized
_logging_initialized = False


# ============================================================================
# Logger Setup
# ============================================================================

def setup_logging(
    log_level: int = DEFAULT_LOG_LEVEL,
    log_to_file: bool = True,
    log_to_console: bool = True,
    log_dir: Optional[Path] = None
) -> None:
    """
    Initialize the logging system with file and console handlers.
    
    Call this once at the start of your application (e.g., in main()).
    
    Args:
        log_level: Logging level (DEBUG, INFO, WARNING, ERROR, CRITICAL)
        log_to_file: Whether to write logs to files
        log_to_console: Whether to print logs to console
        log_dir: Custom log directory (defaults to ./logs)
    """
    global _logging_initialized
    
    if _logging_initialized:
        return
    
    log_directory = log_dir or LOG_DIR
    
    # Create logs directory
    log_directory.mkdir(parents=True, exist_ok=True)
    
    # Get root logger
    root_logger = logging.getLogger()
    root_logger.setLevel(log_level)
    
    # Clear any existing handlers
    root_logger.handlers.clear()
    
    # Create formatter
    formatter = logging.Formatter(LOG_FORMAT, datefmt=LOG_DATE_FORMAT)
    
    # Console handler
    if log_to_console:
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(log_level)
        console_handler.setFormatter(formatter)
        root_logger.addHandler(console_handler)
    
    # File handlers
    if log_to_file:
        # Main log file (all messages)
        main_log_path = log_directory / "audio_capture.log"
        file_handler = RotatingFileHandler(
            main_log_path,
            maxBytes=MAX_LOG_SIZE,
            backupCount=BACKUP_COUNT,
            encoding='utf-8'
        )
        file_handler.setLevel(log_level)
        file_handler.setFormatter(formatter)
        root_logger.addHandler(file_handler)
        
        # Error log file (errors only)
        error_log_path = log_directory / "errors.log"
        error_handler = RotatingFileHandler(
            error_log_path,
            maxBytes=MAX_LOG_SIZE,
            backupCount=BACKUP_COUNT,
            encoding='utf-8'
        )
        error_handler.setLevel(logging.ERROR)
        error_handler.setFormatter(formatter)
        root_logger.addHandler(error_handler)
        
        # Detection log file (for sound detections - useful for analysis)
        detection_log_path = log_directory / "detections.log"
        detection_handler = RotatingFileHandler(
            detection_log_path,
            maxBytes=MAX_LOG_SIZE,
            backupCount=BACKUP_COUNT,
            encoding='utf-8'
        )
        detection_handler.setLevel(logging.INFO)
        detection_handler.setFormatter(formatter)
        detection_handler.addFilter(DetectionFilter())
        root_logger.addHandler(detection_handler)
    
    _logging_initialized = True
    
    # Log startup message
    startup_logger = logging.getLogger("startup")
    startup_logger.info("=" * 60)
    startup_logger.info("Audio Capture System Started")
    startup_logger.info(f"Log level: {logging.getLevelName(log_level)}")
    startup_logger.info(f"Log directory: {log_directory.absolute()}")
    startup_logger.info("=" * 60)


class DetectionFilter(logging.Filter):
    """Filter that only allows detection-related log records."""
    
    def filter(self, record: logging.LogRecord) -> bool:
        # Allow records from the 'detection' logger or containing DETECTION marker
        return (
            record.name == "detection" or 
            record.name.startswith("detection.") or
            "[DETECTION]" in record.getMessage()
        )


def get_logger(name: str) -> logging.Logger:
    """
    Get a logger with the specified name.
    
    Args:
        name: Logger name (typically use __name__ from the calling module)
        
    Returns:
        Configured logger instance
    
    Example:
        logger = get_logger(__name__)
        logger.info("Processing started")
    """
    return logging.getLogger(name)


# ============================================================================
# Decorators for Error Handling
# ============================================================================

def log_exceptions(logger: Optional[logging.Logger] = None, reraise: bool = True):
    """
    Decorator to log exceptions with full traceback.
    
    Args:
        logger: Logger to use (defaults to function's module logger)
        reraise: Whether to re-raise the exception after logging
    
    Example:
        @log_exceptions()
        def risky_function():
            # If this throws, the exception is logged with full traceback
            pass
    """
    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            log = logger or logging.getLogger(func.__module__)
            try:
                return func(*args, **kwargs)
            except Exception as e:
                log.error(
                    f"Exception in {func.__name__}(): {type(e).__name__}: {e}\n"
                    f"Traceback:\n{traceback.format_exc()}"
                )
                if reraise:
                    raise
                return None
        return wrapper
    return decorator


def log_function_call(logger: Optional[logging.Logger] = None, level: int = logging.DEBUG):
    """
    Decorator to log function entry and exit.
    
    Args:
        logger: Logger to use
        level: Log level for the messages
    
    Example:
        @log_function_call()
        def process_audio(filename):
            pass
        # Logs: "Entering process_audio(filename='test.wav')"
        # Logs: "Exiting process_audio -> result"
    """
    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            log = logger or logging.getLogger(func.__module__)
            
            # Format arguments for logging
            args_str = ", ".join([repr(a) for a in args])
            kwargs_str = ", ".join([f"{k}={v!r}" for k, v in kwargs.items()])
            all_args = ", ".join(filter(None, [args_str, kwargs_str]))
            
            log.log(level, f"Entering {func.__name__}({all_args})")
            
            try:
                result = func(*args, **kwargs)
                log.log(level, f"Exiting {func.__name__} -> {type(result).__name__}")
                return result
            except Exception as e:
                log.log(level, f"Exiting {func.__name__} with exception: {type(e).__name__}")
                raise
        return wrapper
    return decorator


# ============================================================================
# Utility Functions
# ============================================================================

def log_detection(
    sound_category: str,
    confidence: float,
    is_alarm: bool,
    audio_file: Optional[str] = None,
    extra_info: Optional[dict] = None
) -> None:
    """
    Log a sound detection event to the dedicated detections log.
    
    Args:
        sound_category: Detected sound category name
        confidence: Model confidence score (0-1)
        is_alarm: Whether this triggered an alarm
        audio_file: Path to the audio file (optional)
        extra_info: Additional info to log (optional)
    """
    logger = logging.getLogger("detection")
    
    alarm_marker = "🚨 ALARM" if is_alarm else "✓"
    
    message = (
        f"[DETECTION] {alarm_marker} | "
        f"Category: {sound_category} | "
        f"Confidence: {confidence:.2%}"
    )
    
    if audio_file:
        message += f" | File: {audio_file}"
    
    if extra_info:
        message += f" | Extra: {extra_info}"
    
    if is_alarm:
        logger.warning(message)
    else:
        logger.info(message)


def log_audio_event(
    event_type: str,
    message: str,
    **kwargs
) -> None:
    """
    Log an audio processing event.
    
    Args:
        event_type: Type of event (recording, processing, error, etc.)
        message: Event message
        **kwargs: Additional key-value pairs to include
    """
    logger = logging.getLogger("audio")
    
    extra = " | ".join([f"{k}={v}" for k, v in kwargs.items()])
    full_message = f"[{event_type.upper()}] {message}"
    if extra:
        full_message += f" | {extra}"
    
    logger.info(full_message)


# ============================================================================
# Test / Demo
# ============================================================================

if __name__ == "__main__":
    # Demo the logging system
    setup_logging(log_level=logging.DEBUG)
    
    logger = get_logger("demo")
    
    logger.debug("This is a debug message")
    logger.info("This is an info message")
    logger.warning("This is a warning message")
    logger.error("This is an error message")
    
    # Test detection logging
    log_detection(
        sound_category="dog",
        confidence=0.87,
        is_alarm=True,
        audio_file="sounds/test.wav"
    )
    
    log_detection(
        sound_category="wind",
        confidence=0.65,
        is_alarm=False
    )
    
    # Test audio event logging
    log_audio_event("recording", "Started recording", threshold=50, rms=62.5)
    
    # Test exception logging decorator
    @log_exceptions(reraise=False)
    def failing_function():
        raise ValueError("This is a test error")
    
    failing_function()
    
    print("\n✓ Check ./logs/ directory for log files")
