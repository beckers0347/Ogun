"""Media file detection and metadata extraction for audio/video files."""

import os
from pathlib import Path

# Common audio and video file extensions
AUDIO_EXTENSIONS = {
    '.mp3', '.wav', '.flac', '.aac', '.ogg', '.m4a', '.wma', '.alac', '.aiff', '.au'
}

VIDEO_EXTENSIONS = {
    '.mp4', '.avi', '.mkv', '.mov', '.wmv', '.flv', '.webm', '.mpeg', '.mpg', '.m4v'
}

MEDIA_EXTENSIONS = AUDIO_EXTENSIONS | VIDEO_EXTENSIONS

# Magic bytes for common media formats
MAGIC_BYTES = {
    # Audio formats
    b'\x49\x44\x33': 'mp3',  # ID3 tag
    b'\x52\x49\x46\x46': 'wav',  # RIFF container (WAVE/AVI disambiguated below)
    b'\x66\x4c\x61\x43': 'flac',  # fLaC header
    b'\x4f\x67\x67\x53': 'ogg',  # Ogg container
    b'\x00\x00\x00\x18\x66\x74\x79\x70': 'mp4',  # MP4/M4V ISO base media header
    b'\x00\x00\x00\x20\x66\x74\x79\x70': 'mp4',  # MP4 header (alternative)
    b'\x1a\x45\xdf\xa3': 'mkv',  # Matroska header
    b'\x00\x00\x01\x00': 'mov',  # QuickTime header
}

# Format-specific metadata extraction functions
def _extract_mp3_metadata(file_path: Path) -> dict[str, str]:
    """Extract basic metadata from MP3 file."""
    try:
        import mutagen.mp3
        audio = mutagen.mp3.MP3(str(file_path))
        return {
            'format': 'mp3',
            'duration': str(audio.info.length),
            'bitrate': str(audio.info.bitrate),
            'sample_rate': str(audio.info.sample_rate)
        }
    except ImportError:
        # Fallback if mutagen is not available
        return {'format': 'mp3', 'duration': 'unknown'}

def _extract_wav_metadata(file_path: Path) -> dict[str, str]:
    """Extract basic metadata from WAV file."""
    try:
        import wave
        with wave.open(str(file_path), 'r') as wav_file:
            frames = wav_file.getnframes()
            rate = wav_file.getframerate()
            duration = frames / float(rate)
            return {
                'format': 'wav',
                'duration': str(duration),
                'sample_rate': str(rate),
                'channels': str(wav_file.getnchannels()),
                'bits_per_sample': str(wav_file.getsampwidth() * 8)
            }
    except Exception:
        return {'format': 'wav', 'duration': 'unknown'}

def _extract_mp4_metadata(file_path: Path) -> dict[str, str]:
    """Extract basic metadata from MP4 file."""
    try:
        import mutagen.mp4
        audio = mutagen.mp4.MP4(str(file_path))
        return {
            'format': 'mp4',
            'duration': str(audio.info.length),
            'bitrate': str(audio.info.bitrate)
        }
    except ImportError:
        # Fallback if mutagen is not available
        return {'format': 'mp4', 'duration': 'unknown'}

def _extract_avi_metadata(file_path: Path) -> dict[str, str]:
    """Extract basic metadata from AVI file."""
    try:
        import cv2
        cap = cv2.VideoCapture(str(file_path))
        fps = cap.get(cv2.CAP_PROP_FPS)
        frame_count = cap.get(cv2.CAP_PROP_FRAME_COUNT)
        duration = frame_count / fps if fps > 0 else 0
        cap.release()
        return {
            'format': 'avi',
            'duration': str(duration),
            'fps': str(fps)
        }
    except ImportError:
        # Fallback if OpenCV is not available
        return {'format': 'avi', 'duration': 'unknown'}

def _extract_flac_metadata(file_path: Path) -> dict[str, str]:
    """Extract basic metadata from FLAC file."""
    try:
        import mutagen.flac
        audio = mutagen.flac.FLAC(str(file_path))
        return {
            'format': 'flac',
            'duration': str(audio.info.length),
            'sample_rate': str(audio.info.sample_rate),
            'bits_per_sample': str(audio.info.bits_per_sample)
        }
    except ImportError:
        # Fallback if mutagen is not available
        return {'format': 'flac', 'duration': 'unknown'}

def _extract_ogg_metadata(file_path: Path) -> dict[str, str]:
    """Extract basic metadata from OGG file."""
    try:
        import mutagen.oggvorbis
        audio = mutagen.oggvorbis.OggVorbis(str(file_path))
        return {
            'format': 'ogg',
            'duration': str(audio.info.length),
            'bitrate': str(audio.info.bitrate)
        }
    except ImportError:
        # Fallback if mutagen is not available
        return {'format': 'ogg', 'duration': 'unknown'}

# Map format to metadata extraction function
METADATA_EXTRACTORS = {
    'mp3': _extract_mp3_metadata,
    'wav': _extract_wav_metadata,
    'mp4': _extract_mp4_metadata,
    'avi': _extract_avi_metadata,
    'flac': _extract_flac_metadata,
    'ogg': _extract_ogg_metadata,
}

def detect_media_type(file_path: str) -> str | None:
    """
    Detect media type of a file by extension and magic bytes.
    
    Args:
        file_path (str): Path to the file
        
    Returns:
        Optional[str]: Media type ('audio' or 'video') or None if not recognized
    """
    path = Path(file_path)
    
    # Check extension first
    if path.suffix.lower() in AUDIO_EXTENSIONS:
        return 'audio'
    elif path.suffix.lower() in VIDEO_EXTENSIONS:
        return 'video'
    
    # If no extension match, check magic bytes
    try:
        with open(path, 'rb') as f:
            header = f.read(16)  # Read first 16 bytes
            
        for magic_bytes, format_name in MAGIC_BYTES.items():
            if header.startswith(magic_bytes):
                if format_name in ['mp3', 'wav', 'flac', 'ogg']:
                    return 'audio'
                elif format_name in ['mp4', 'avi', 'mkv', 'mov', 'm4v']:
                    return 'video'
    except OSError:
        pass
    
    return None

def get_file_type(file_path: str) -> str | None:
    """
    Get the specific file type of a media file.
    
    Args:
        file_path (str): Path to the file
        
    Returns:
        Optional[str]: Specific format name or None if not recognized
    """
    path = Path(file_path)
    
    # Check extension first
    ext = path.suffix.lower()
    if ext in AUDIO_EXTENSIONS or ext in VIDEO_EXTENSIONS:
        # Map common extensions to their format names
        format_map = {
            '.mp3': 'mp3', '.wav': 'wav', '.flac': 'flac', '.ogg': 'ogg',
            '.m4a': 'm4a', '.wma': 'wma', '.aiff': 'aiff', '.au': 'au',
            '.mp4': 'mp4', '.avi': 'avi', '.mkv': 'mkv', '.mov': 'mov',
            '.wmv': 'wmv', '.flv': 'flv', '.webm': 'webm', '.mpeg': 'mpeg'
        }
        return format_map.get(ext, ext[1:])  # Remove the dot
    
    # If no extension match, check magic bytes
    try:
        with open(path, 'rb') as f:
            header = f.read(16)  # Read first 16 bytes
            
        for magic_bytes, format_name in MAGIC_BYTES.items():
            if header.startswith(magic_bytes):
                return format_name
    except OSError:
        pass
    
    return None

def extract_metadata(file_path: str) -> dict[str, str]:
    """
    Extract metadata from a media file.
    
    Args:
        file_path (str): Path to the media file
        
    Returns:
        Dict[str, str]: Dictionary containing metadata information
        
    Raises:
        ValueError: If file is not a valid media file or cannot be read
    """
    if not os.path.exists(file_path):
        raise ValueError(f"File does not exist: {file_path}")
    
    # Check if it's a valid media file
    file_type = get_file_type(file_path)
    if not file_type:
        raise ValueError(f"Unsupported or invalid media file: {file_path}")
    
    # Get basic file information
    stat = os.stat(file_path)
    size = str(stat.st_size)
    
    metadata = {
        'path': file_path,
        'size': size,
        'format': file_type,
        'type': detect_media_type(file_path) or 'unknown'
    }
    
    # Extract format-specific metadata
    extractor = METADATA_EXTRACTORS.get(file_type)
    if extractor:
        try:
            format_metadata = extractor(Path(file_path))
            metadata.update(format_metadata)
        except Exception:
            # If extraction fails, continue with basic info
            pass
    
    return metadata

def is_valid_media_file(file_path: str) -> bool:
    """
    Check if a file is a valid media file.
    
    Args:
        file_path (str): Path to the file
        
    Returns:
        bool: True if file is a valid media file, False otherwise
    """
    try:
        return detect_media_type(file_path) is not None
    except Exception:
        return False

def validate_media_file(file_path: str) -> dict[str, str]:
    """
    Validate and extract metadata from a media file.
    
    Args:
        file_path (str): Path to the media file
        
    Returns:
        Dict[str, str]: Validation result with metadata
        
    Raises:
        ValueError: If file is not a valid media file or cannot be read
    """
    if not os.path.exists(file_path):
        raise ValueError(f"File does not exist: {file_path}")
    
    # Check if it's a valid media file
    if not is_valid_media_file(file_path):
        raise ValueError(f"Invalid media file: {file_path}")
    
    return extract_metadata(file_path)

def search_media_files(workspace, pattern: str = None, suffixes: list[str] = None) -> list[dict[str, str]]:
    """
    Search for media files in workspace.
    
    Args:
        workspace: Workspace object
        pattern (str): Regex pattern to match file names
        suffixes (List[str]): List of file extensions to search for
        
    Returns:
        List[Dict[str, str]]: List of dictionaries containing file metadata
    """
    if suffixes is None:
        suffixes = list(MEDIA_EXTENSIONS)
    
    files = []
    try:
        # Search for media files in workspace
        for path in workspace.iter_files(suffixes):
            try:
                metadata = validate_media_file(str(path))
                files.append(metadata)
            except ValueError:
                # Skip invalid files
                continue
    except Exception:
        pass
    
    return files

