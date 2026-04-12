"""
Real-time Audio Capture and Sound Detection System.
Monitors audio input, detects sounds above threshold, and triggers classification.

Usage:
    python audio_capture_detect_alarm.py              # Use default threshold (50)
    python audio_capture_detect_alarm.py 30           # Custom threshold
    python audio_capture_detect_alarm.py --threshold 30 --timeout 5
"""

import pyaudio
import math
import struct
import wave
import time
import os
import sys
import signal
import argparse
from datetime import datetime
from pathlib import Path
from typing import Optional, List
from dataclasses import dataclass

from resampleaudio import resample_audio
from predict_sound_category import check_sound, initialize as init_predictor
from logger_config import setup_logging, get_logger, log_audio_event, log_exceptions


# ============================================================================
# Configuration
# ============================================================================

@dataclass
class AudioConfig:
    """Audio recording configuration."""
    threshold: int = 50              # RMS threshold to trigger recording
    chunk_size: int = 1024           # Audio buffer size
    format: int = pyaudio.paInt16    # Audio format
    channels: int = 1                # Mono recording
    sample_rate: int = 16000         # Sample rate (will be overridden by device)
    sample_width: int = 2            # Bytes per sample
    timeout_length: float = 5.0      # Seconds of silence before stopping recording
    max_recording_duration: float = 30.0  # Maximum recording length (safety limit)


# Paths
SOUNDS_DIR = Path("./sounds")
SPECTROGRAM_DIR = Path("./spectrograms")
RESAMPLED_DIR = Path("./re-sampled-audio")

# Audio normalization constant
SHORT_NORMALIZE = 1.0 / 32768.0

# Initialize logging
setup_logging()
logger = get_logger(__name__)


# ============================================================================
# Signal Handling
# ============================================================================

class GracefulExit:
    """Handle graceful shutdown on SIGINT/SIGTERM."""
    
    def __init__(self):
        self.should_exit = False
        signal.signal(signal.SIGINT, self._handler)
        signal.signal(signal.SIGTERM, self._handler)
    
    def _handler(self, signum, frame):
        logger.info(f"Received signal {signum}, initiating graceful shutdown...")
        self.should_exit = True


# ============================================================================
# Audio Recorder
# ============================================================================

class AudioRecorder:
    """
    Records audio from the default input device and triggers sound classification.
    
    Attributes:
        config: Audio configuration settings
        pyaudio_instance: PyAudio instance
        stream: Audio input stream
    """
    
    def __init__(self, config: Optional[AudioConfig] = None):
        """
        Initialize the audio recorder.
        
        Args:
            config: Audio configuration (uses defaults if not provided)
        """
        self.config = config or AudioConfig()
        self.pyaudio_instance: Optional[pyaudio.PyAudio] = None
        self.stream: Optional[pyaudio.Stream] = None
        self.exit_handler = GracefulExit()
        
        self._ensure_directories()
        self._initialize_audio()
    
    def _ensure_directories(self) -> None:
        """Create required directories if they don't exist."""
        for directory in [SOUNDS_DIR, SPECTROGRAM_DIR, RESAMPLED_DIR]:
            directory.mkdir(parents=True, exist_ok=True)
            logger.debug(f"Ensured directory exists: {directory}")
    
    @log_exceptions(reraise=True)
    def _initialize_audio(self) -> None:
        """Initialize PyAudio and open the input stream."""
        logger.info("Initializing audio system...")
        
        self.pyaudio_instance = pyaudio.PyAudio()
        
        # Get default input device info
        try:
            device_info = self.pyaudio_instance.get_default_input_device_info()
            device_name = device_info.get('name', 'Unknown')
            device_rate = int(device_info.get('defaultSampleRate', self.config.sample_rate))
            
            logger.info(f"Audio device: {device_name}")
            logger.info(f"Sample rate: {device_rate} Hz")
            
            # Update config with actual device sample rate
            self.config.sample_rate = device_rate
            
        except IOError as e:
            logger.error(f"No audio input device found: {e}")
            raise RuntimeError("No audio input device available. Check your microphone connection.")
        
        # Open audio stream
        try:
            self.stream = self.pyaudio_instance.open(
                format=self.config.format,
                channels=self.config.channels,
                rate=self.config.sample_rate,
                input=True,
                output=False,  # We don't need output
                frames_per_buffer=self.config.chunk_size
            )
            logger.info("Audio stream opened successfully")
            
        except IOError as e:
            logger.error(f"Failed to open audio stream: {e}")
            self._cleanup()
            raise
    
    @staticmethod
    def calculate_rms(frame: bytes, sample_width: int = 2) -> float:
        """
        Calculate the Root Mean Square (RMS) of an audio frame.
        
        Args:
            frame: Raw audio bytes
            sample_width: Bytes per sample
        
        Returns:
            RMS value scaled by 1000
        """
        count = len(frame) // sample_width
        format_str = f"{count}h"
        
        try:
            shorts = struct.unpack(format_str, frame)
        except struct.error:
            return 0.0
        
        sum_squares = sum((sample * SHORT_NORMALIZE) ** 2 for sample in shorts)
        rms = math.sqrt(sum_squares / max(count, 1))
        
        return rms * 1000
    
    @log_exceptions(reraise=False)
    def record(self) -> Optional[Path]:
        """
        Record audio until silence is detected.
        
        Returns:
            Path to the saved audio file, or None if recording failed
        """
        log_audio_event("recording", "Started recording", threshold=self.config.threshold)
        
        frames: List[bytes] = []
        start_time = time.time()
        silence_deadline = time.time() + self.config.timeout_length
        
        while time.time() <= silence_deadline:
            # Check for graceful exit
            if self.exit_handler.should_exit:
                logger.info("Recording interrupted by shutdown signal")
                return None
            
            # Safety limit on recording duration
            if time.time() - start_time > self.config.max_recording_duration:
                logger.warning(f"Recording exceeded max duration ({self.config.max_recording_duration}s), stopping")
                break
            
            try:
                data = self.stream.read(self.config.chunk_size, exception_on_overflow=False)
                rms_value = self.calculate_rms(data, self.config.sample_width)
                
                # Reset silence deadline if sound detected
                if rms_value >= self.config.threshold:
                    silence_deadline = time.time() + self.config.timeout_length
                
                frames.append(data)
                
            except IOError as e:
                logger.error(f"Error reading audio stream: {e}")
                break
        
        if not frames:
            logger.warning("No audio data captured")
            return None
        
        # Calculate recording duration
        duration = len(frames) * self.config.chunk_size / self.config.sample_rate
        log_audio_event("recording", "Finished recording", duration_seconds=f"{duration:.2f}")
        
        return self._save_recording(b''.join(frames))
    
    def _save_recording(self, recording: bytes) -> Optional[Path]:
        """
        Save recorded audio to a WAV file.
        
        Args:
            recording: Raw audio bytes
        
        Returns:
            Path to saved file, or None on failure
        """
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        filename = SOUNDS_DIR / f"sound_{timestamp}.wav"
        
        try:
            with wave.open(str(filename), 'wb') as wf:
                wf.setnchannels(self.config.channels)
                wf.setsampwidth(self.pyaudio_instance.get_sample_size(self.config.format))
                wf.setframerate(self.config.sample_rate)
                wf.writeframes(recording)
            
            log_audio_event("save", f"Saved recording", file=str(filename))
            return filename
            
        except IOError as e:
            logger.error(f"Failed to save recording: {e}")
            return None
    
    @log_exceptions(reraise=False)
    def process_recording(self, audio_file: Path) -> Optional[str]:
        """
        Process a recording through the classification pipeline.
        
        Args:
            audio_file: Path to the audio file
        
        Returns:
            Classification result string, or None on failure
        """
        log_audio_event("processing", "Starting audio processing", file=str(audio_file))
        
        # Resample audio
        try:
            resampled_file = resample_audio(str(audio_file))
            if not resampled_file:
                logger.error("Audio resampling failed")
                return None
        except Exception as e:
            logger.error(f"Resampling error: {e}")
            return None
        
        # Generate spectrogram filename
        audio_name = Path(resampled_file).stem
        spectrogram_file = SPECTROGRAM_DIR / f"{audio_name}.png"
        
        # Create spectrogram (import here to avoid circular imports)
        try:
            from createspectrogram import create_spectrogram
            create_spectrogram(resampled_file)
        except Exception as e:
            logger.error(f"Spectrogram generation failed: {e}")
            return None
        
        # Classify sound
        try:
            result = check_sound(str(spectrogram_file))
            log_audio_event("classification", "Classification complete", result=result)
            return result
        except Exception as e:
            logger.error(f"Sound classification failed: {e}")
            return None
    
    def listen(self) -> None:
        """
        Main listening loop. Monitors audio and triggers recording when threshold exceeded.
        """
        logger.info("=" * 60)
        logger.info("Audio Monitoring Started")
        logger.info(f"Threshold: {self.config.threshold}")
        logger.info(f"Timeout: {self.config.timeout_length}s")
        logger.info("Adjust microphone sensitivity in OS settings if needed")
        logger.info("Press Ctrl+C to stop")
        logger.info("=" * 60)
        
        # Initialize the prediction model
        logger.info("Loading classification model...")
        try:
            init_predictor()
        except Exception as e:
            logger.error(f"Failed to initialize predictor: {e}")
            return
        
        while not self.exit_handler.should_exit:
            try:
                data = self.stream.read(self.config.chunk_size, exception_on_overflow=False)
                rms_value = self.calculate_rms(data, self.config.sample_width)
                
                if rms_value > self.config.threshold:
                    logger.info(f"Sound detected (RMS: {rms_value:.1f})")
                    
                    # Record audio
                    audio_file = self.record()
                    
                    if audio_file:
                        # Process and classify
                        result = self.process_recording(audio_file)
                        
                        if result:
                            logger.info(f"Detection result: {result}")
                    
                    logger.info("Returning to listening...")
                    
            except IOError as e:
                logger.error(f"Audio stream error: {e}")
                # Try to recover
                time.sleep(1)
                try:
                    self._initialize_audio()
                except Exception:
                    logger.error("Failed to recover audio stream, exiting")
                    break
            
            except Exception as e:
                logger.error(f"Unexpected error in listen loop: {e}")
                time.sleep(0.5)
        
        logger.info("Monitoring stopped")
    
    def _cleanup(self) -> None:
        """Clean up audio resources."""
        logger.debug("Cleaning up audio resources...")
        
        if self.stream is not None:
            try:
                self.stream.stop_stream()
                self.stream.close()
            except Exception as e:
                logger.warning(f"Error closing stream: {e}")
        
        if self.pyaudio_instance is not None:
            try:
                self.pyaudio_instance.terminate()
            except Exception as e:
                logger.warning(f"Error terminating PyAudio: {e}")
        
        logger.debug("Cleanup complete")
    
    def __enter__(self):
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        self._cleanup()
        return False


# ============================================================================
# Main
# ============================================================================

def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description='Real-time Audio Capture and Sound Detection',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    parser.add_argument(
        'threshold',
        type=int,
        nargs='?',
        default=50,
        help='RMS threshold to trigger recording (higher = less sensitive)'
    )
    
    parser.add_argument(
        '--timeout', '-t',
        type=float,
        default=5.0,
        help='Seconds of silence before stopping recording'
    )
    
    parser.add_argument(
        '--max-duration', '-m',
        type=float,
        default=30.0,
        help='Maximum recording duration in seconds'
    )
    
    return parser.parse_args()


def main():
    """Main entry point."""
    args = parse_args()
    
    config = AudioConfig(
        threshold=args.threshold,
        timeout_length=args.timeout,
        max_recording_duration=args.max_duration
    )
    
    try:
        with AudioRecorder(config) as recorder:
            recorder.listen()
            
    except KeyboardInterrupt:
        logger.info("Interrupted by user")
    except Exception as e:
        logger.error(f"Fatal error: {e}")
        sys.exit(1)
    finally:
        logger.info("Audio capture system shut down")


if __name__ == "__main__":
    main()
