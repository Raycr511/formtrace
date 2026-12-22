# Formtrace

A zero-build, client-side browser app for scanning people in a video with **MediaPipe Pose Landmarker**, inspecting their 3D body models in **Three.js**, and exporting `.glb`, `.obj`, `.stl`, or `.usdz` meshes.

## Core rule: Heads stay missing

If a person’s head never clearly appears inside the video frame, their 3D mannequin—and every exported 3D mesh—ends cleanly at the neck with zero hallucinated head geometry.

## Features

- **Client-side video pose scanning (`pose.js`)**: Samples frames across the chosen clip range locally in the browser (no video leaves your device), tracks multiple people across frames, and computes visible-body coverage, orientation, timestamps, and head visibility.
- **Interactive 3D studio (`viewer3d.js`)**: Renders a sculpted anatomical mannequin in each person's best detected pose from the clip (with a toggle to normalized neutral **A-pose**), orbit/zoom controls, camera presets (`FRONT`, `SIDE`, `BACK`, `RESET`), and real metric bounds.
- **Working 3D exports**: Export the selected person's mesh directly to **GLB**, **OBJ**, **STL**, or **USDZ** right in the browser.

## Running locally

Because the app uses native ES modules (`index.html`, `pose.js`, `viewer3d.js`), serve the folder over HTTP (no build step needed):

```bash
python3 -m http.server 8000
```

Then open `http://localhost:8000` in a modern browser. (GitHub Pages works directly out of the box.)
