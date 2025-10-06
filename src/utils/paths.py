import os

def get_audio_data_path(filename):
    """Returns the full path to the audio data file."""
    return os.path.join(os.path.dirname(__file__), '../data/audio', filename)

def get_video_data_path(filename):
    """Returns the full path to the video data file."""
    return os.path.join(os.path.dirname(__file__), '../data/video', filename)

def get_model_path(model_name):
    """Returns the full path to the specified model file."""
    return os.path.join(os.path.dirname(__file__), '../../models', model_name)

def get_config_path(filename):
    """Returns the full path to the configuration file."""
    return os.path.join(os.path.dirname(__file__), '../configs', filename)

def get_script_path(script_name):
    """Returns the full path to the specified script."""
    return os.path.join(os.path.dirname(__file__), '../scripts', script_name)