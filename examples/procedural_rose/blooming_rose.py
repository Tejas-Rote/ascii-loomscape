import numpy as np

from engine.animation.base import Animation, PropertyPath
from engine.animation.easing import ease_in_out_quad
from engine.animation.keyframe import Keyframe
from engine.animation.timeline import Timeline
from engine.core.camera import OrthographicCamera
from engine.core.evaluation import EvaluationContext
from engine.core.scene import Scene
from engine.geometry.organic.rose import Rose, RoseConfig
from engine.rendering.ascii.renderer import ASCIIRenderer
from engine.rendering.config import ColourMode, RenderConfig, SamplingQuality


def create_blooming_rose():
    scene = Scene("A Rose in Bloom")
    rose = Rose(config=RoseConfig(seed=23, petals_per_layer=(5, 7, 9, 11)), bloom=0.0)
    scene.add(rose)
    scene.add_animation(
        Animation(
            target=rose,
            property_path=PropertyPath("bloom"),
            timeline=Timeline([Keyframe(0.0, 0.0), Keyframe(6.0, 1.0)]),
            easing=ease_in_out_quad,
        )
    )
    return scene, rose


def create_rose_camera() -> OrthographicCamera:
    """Frame the complete rose, including its bloom and stem."""
    return OrthographicCamera(
        width=120,
        height=60,
        position=np.array([0.0, 10.5, 0.0]),
        view_height=26.0,
    )


def render_bloom_frame(time: float, *, colour: bool = True):
    scene, _ = create_blooming_rose()
    evaluated = scene.evaluate(EvaluationContext.from_time(time, fps=30))
    camera = create_rose_camera()
    config = RenderConfig(
        columns=120,
        rows=60,
        colour_mode=ColourMode.TRUECOLOUR if colour else ColourMode.MONOCHROME,
        sampling_quality=SamplingQuality.STANDARD,
        glyph_palette="dense",
    )
    return ASCIIRenderer(config).render(evaluated, camera)
