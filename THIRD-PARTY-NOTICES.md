# Third-party notices

## tinyasr

TinyAsr.NET is a C# port of [tinyasr](https://github.com/dkaraush/tinyasr), licensed under the Apache License 2.0
(see LICENSE). The code was rewritten in C# with its own kernels and threading. The model file `en-ru-uk.tzf.gz` in the
package TinyAsr.NET.Models.EnRuUk is redistributed unchanged under the same license. According to its authors the models
were trained primarily on [YODAS v3](https://huggingface.co/datasets/espnet/yodas3) (ESPnet, CC BY 3.0).

## Silero VAD

`silero_vad.onnx` in the package TinyAsr.NET.Models.EnRuUk is redistributed unchanged from
[Silero VAD](https://github.com/snakers4/silero-vad).

MIT License

Copyright (c) 2020-present Silero Team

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

## Test recordings

The recordings in `tests/TinyAsr.NET.Tests/audio` come from FLEURS (Conneau et al., 2022), CC BY 4.0. They are not part
of any package.
