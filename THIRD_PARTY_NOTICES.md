# Third-party notices

IZANAGI is developed by Karim El Hannouti. Its own code and guides are under the PolyForm Noncommercial License 1.0.0, see [LICENSE.md](LICENSE.md).

That licence does **not** cover the work of others. Each part below keeps its own licence. Where several licences apply, you must comply with all applicable licence terms.

## Parts that are in this repository

| Part | Where | By | Licence |
|---|---|---|---|
| Sample meshes, the bodies, and pictures of them | `samples/`, `bodies/`, `docs/` | Made with ActionMesh V2 by Meta | FAIR Noncommercial Research License, text in `samples/` and `bodies/` |
| TAPNext++, the shape of the network without its weights, and the code that runs it | `tools/tapnextpp.onnx`, `tools/tapnextpp.json`, `tools/tapnext.py` | Google DeepMind, Copyright 2026 Google LLC. Converted to ONNX and changed for IZANAGI | Apache License 2.0, text in `tools/LICENSE_TAPNext_Apache-2.0.txt` |
| Instant Meshes, as the Python package pynanoinstantmeshes 0.0.3 | `tools/quadlib/` | Wenzel Jakob, Marco Tarini, Daniele Panozzo, Olga Sorkine-Hornung. Python package by Mark Boss | BSD 3-Clause, text in `tools/quadlib/` |

## Parts that are not in this repository

IZANAGI downloads these when you press "Get IZANAGI ready", or you get them yourself.

| Part | What it does | Licence |
|---|---|---|
| [ActionMesh V2](https://github.com/facebookresearch/ActionMeshV2), Meta | Turns the video into a moving mesh | FAIR Noncommercial Research License: research only, no commercial use |
| [SuperAnimal-Quadruped](https://huggingface.co/mwmathis/DeepLabCutModelZoo-SuperAnimal-Quadruped), Mathis Lab, EPFL | Finds the joints of an animal | Modified MIT: academic, non-commercial use only. Commercial use needs a licence from EPFL |
| [TAPNext++](https://github.com/google-deepmind/tapnet), Google DeepMind, the weights | Follows points through the video | Apache License 2.0 |
| [Depth Anything V2 Small](https://github.com/DepthAnything/Depth-Anything-V2), as [ONNX by fabio-sim](https://github.com/fabio-sim/Depth-Anything-ONNX) | Reads the depth | Apache License 2.0 |
| [IS-Net](https://github.com/xuebinqin/DIS), the file `isnet-general-use.onnx` from [rembg](https://github.com/danielgatis/rembg) | Cuts the animal out of the video | Code: Apache License 2.0. The authors do not state a licence for the weights |
| [Advanced Skeleton](https://animationstudios.com.au/advanced-skeleton/), Animation Studios | Builds the controls | Its own licence. Free for private use, a licence is needed for work |
| Autodesk Maya | Runs everything | Autodesk's own terms |
| numpy, scipy, OpenCV, ONNX Runtime, PyTorch | Calculations | Their own open source licences |

The optional AI texture uses the image service of Google or OpenAI with your own key. Their terms apply to what you send and to what you get back.

## Research to cite

- ActionMesh V2, Meta
- Ye et al., "SuperAnimal pretrained pose estimation models for behavioral analysis", Nature Communications 2024
- TAPNext++, Google DeepMind
- Depth Anything V2
- Jakob et al., "Instant Field-Aligned Meshes", 2015
- Qin et al., "Highly Accurate Dichotomous Image Segmentation", 2022

## In short

IZANAGI's own code is available for non-commercial use under the PolyForm Noncommercial License 1.0.0. Some parts restrict you further: ActionMesh V2 is for non-commercial research, and SuperAnimal for academic, non-commercial purposes.

For a commercial licence of IZANAGI's own code, write to Karim El Hannouti: [karimelhannouti.com](https://karimelhannouti.com). Such a licence does not extend to the parts of others.
