"""Backend helpers for the BioMotion Simulator Home dashboard."""

def get_dashboard_summary():
    """Return static dashboard metadata used by the Home frontend."""
    return {
        "application": "BioMotion Simulator",
        "modules": ["Motion System", "Musculoskeletal", "Simulation", "3D Model", "Results"],
        "version": "1.0.0",
    }
