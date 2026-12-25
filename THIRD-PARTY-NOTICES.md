# Third-party notices

## Fraunhofer Italia piston assembly recordings

`images/real-piston.png` contains three frames from https://huggingface.co/datasets/fhi/piston-assembly-recordings, cropped and labeled.

```
MIT License

Copyright (c) 2026 vision-assembly-assistance contributors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## DINOv2

The model file in this repository's release is DINOv2 ViT-S/14 by Meta (https://github.com/facebookresearch/dinov2), converted to TFLite with
`scripts/export_dinov2.py`: fixed input size, weights unchanged. Copyright (c) Meta Platforms, Inc. and affiliates. Licensed under the Apache License,
Version 2.0, the same text as in `LICENSE`.
