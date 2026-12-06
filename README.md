# Pixel Nets demos

Every pixel gets its own tiny neural net, and your GPU runs up to a million of them every frame. They light 2D art
and 3D models live in the browser, with shadows, reflections and light that keeps bouncing.

[![A green toy car in a ruin, its headlights on: the left half of the picture is made of voxels, the right half is sharp](img/voxels-pixels.jpg)](https://kornellvarga.github.io/pixel-nets-demos/voxel-lab/#car-pixels)

**[Open the demos](https://kornellvarga.github.io/pixel-nets-demos/)** (most need WebGL2)

- [Voxel lab](https://kornellvarga.github.io/pixel-nets-demos/voxel-lab/): a ruin in 3D, with one net per voxel or
  one per screen pixel. Orbit the camera, drag the lantern, or load your own `.glb` model.
- [Toy car](https://kornellvarga.github.io/pixel-nets-demos/voxel-lab/#car-pixels): 2.2% off from Blender on screen,
  averaged over 24 cameras and suns never used for training. The page shows all 24 side by side.
- [Scene](https://kornellvarga.github.io/pixel-nets-demos/scene/): lava, a lantern and a glass lens, with caustics
  and embers that light what they pass.
- [Object lab](https://kornellvarga.github.io/pixel-nets-demos/object-lab/): load your own image, paint materials and
  move the light.
- [Photo lab](https://kornellvarga.github.io/pixel-nets-demos/photo-lab/): turns 3 to 20 photos of one object, lit
  from different sides, into an object you can relight.
- [Render lab](https://kornellvarga.github.io/pixel-nets-demos/render-lab/): nets fitted to Blender renders, checked on
  16 lights they never saw.
- [Flashlight Siege](https://kornellvarga.github.io/pixel-nets-demos/siege/): a survival shooter for phones, lit by
  the sun, the moon, street lamps, campfires and your flashlight.

## Using it

Copyright 2026 [Kornél Lajos Varga](https://github.com/kornellvarga). All rights reserved. Play with the demos and
share the links freely; what you make with them is yours. The code here is not open source. To use it in a project,
[open an issue](https://github.com/kornellvarga/pixel-nets-demos/issues).

The toy car is by Guido Odendahl and Eric Chadwick, from the
[Khronos glTF sample assets](https://github.com/KhronosGroup/glTF-Sample-Assets/tree/main/Models/ToyCar) (CC0).
