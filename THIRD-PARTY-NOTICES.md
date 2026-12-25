# Third-party notices

This repository is licensed under the GNU General Public License version 3 (`LICENSE`). The code listed here was taken
from, ported from or written after other projects, and keeps their notices. Libraries installed from
`engine/requirements*.lock` are not part of this repository and carry their own licences.

## Code

### mlx-vlm 0.8.3 (MIT)

`engine/aigc_engine/sam3/`: the SAM 3 model code of `models/sam3`. The same text is in
`engine/aigc_engine/sam3/LICENSE`. Its geometry encoder is ported to match `Sam3GeometryEncoder` of Hugging Face
Transformers (Apache-2.0, "Copyright 2025 The Meta AI Authors and The HuggingFace Team. All rights reserved.").
<https://github.com/Blaizzy/mlx-vlm>

```text
MIT License

Copyright © 2025 Prince Canuma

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

### nunif (MIT)

`engine/aigc_engine/waifu2x_swin.py`: the waifu2x swin_unet v3 network, its tiling and its seam blending.
<https://github.com/nagadomi/nunif>

```text
The MIT License

Copyright (C) 2019-2023 nagadomi <https://github.com/nagadomi/>

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in
all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
THE SOFTWARE.
```

### LaMa (Apache-2.0)

`engine/aigc_engine/lama.py`: the FFCResNetGenerator of big-lama, written from the paper's code.
<https://github.com/advimman/lama>. "Copyright [2021] Samsung Research". Its Fourier
convolutions come from <https://github.com/pkumivision/FFC>, "Copyright 2022 Lu Chi". Both are licensed under the Apache
License 2.0 (text below).

### mflux 0.24.0 (MIT)

`engine/aigc_engine/pytorch/`: PyTorch twins of mflux's models and pipelines (Z-Image-Turbo, Anima, FLUX.2 klein,
Qwen-Image-2.1, Qwen3.5 and Qwen3-VL, the MOSS transformer and VAE) and of its adapter rules. `engine/mflux_fixes.py`
and `engine/aigc_engine/moss_vision.py` replace or build on parts of it.
<https://github.com/mflux-community/mflux>

```text
MIT License

Copyright (c) 2026 Filip Strand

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

mflux describes itself as a port of models from Hugging Face Diffusers and Transformers, and marks its Qwen-Image-2.1
code "Copyright 2026 The Qwen Team and The HuggingFace Team" (Apache-2.0); the twins of that code follow it.

### MLX (MIT)

`engine/aigc_engine/pytorch/noise.py`: MLX's random number generator, in numpy.
<https://github.com/ml-explore/mlx>

```text
MIT License

Copyright © 2023 Apple Inc.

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

### Hugging Face Diffusers and Transformers (Apache-2.0)

The PyTorch models read checkpoints in these libraries' tensor names and layouts and follow their computation
(FLUX.2 klein and its VAE follow Diffusers). Diffusers names in its files for FLUX.2: "Copyright
2025 Black Forest Labs, The HuggingFace Team and The InstantX Team. All rights reserved." (transformer) and "Copyright
2026 The HuggingFace Team. All rights reserved." (VAE). Transformers: "Copyright 2018- The Hugging Face team. All rights
reserved." <https://github.com/huggingface/diffusers>, <https://github.com/huggingface/transformers>

### ComfyUI (GPL-3.0)

`engine/aigc_engine/moss_reference.py` (the sigma schedule), `moss_rope.py`, `moss_vision.py` and
`moss_vision_inputs.py` reproduce what ComfyUI computes for MOSS-Image and Qwen3.5, so that both give the same numbers.
`engine/tests/moss_comfy_reference.py` compares with an installed ComfyUI. Licensed under the GNU General Public License
version 3 (`LICENSE`). ComfyUI's sources say "Copyright (C) 2024 Comfy".
<https://github.com/comfyanonymous/ComfyUI>

## Model weights

The engine downloads these on request (`engine/model_presence.py`); none is part of this repository. The holder is quoted
where the licence or the page has a copyright line; otherwise the publisher or author is named as the page gives it.
Read the page before you use a model, above all for anything commercial.

| Parts | Source | Licence | Copyright holder or author |
|---|---|---|---|
| `moss/main` | [mflux-community/moss-image-sft-mflux-q8](https://huggingface.co/mflux-community/moss-image-sft-mflux-q8) | Apache-2.0 | OpenMOSS-Team, MOSS-Image (authors: MOSI. AI); converted by mflux-community |
| `moss/turbo4` | [akhaliq/MOSS-Image-SFT-4-steps](https://huggingface.co/akhaliq/MOSS-Image-SFT-4-steps) | Apache-2.0 | akhaliq; from OpenMOSS-Team, MOSS-Image (authors: MOSI. AI) and lodestones |
| `moss/dmd8` | [lodestones/MOSS-Image-SFT-8-steps-dmd](https://huggingface.co/lodestones/MOSS-Image-SFT-8-steps-dmd) | Apache-2.0 | lodestones; from OpenMOSS-Team, MOSS-Image (authors: MOSI. AI) |
| `moss/vision` | [Comfy-Org/MOSS-Image](https://huggingface.co/Comfy-Org/MOSS-Image) | Apache-2.0 | Comfy-Org; from OpenMOSS-Team, MOSS-Image (authors: MOSI. AI) |
| `moss/crown` | [S3ckn11g0r/CROWN-MOSS-Image-Edit-Anime2Real-1to1](https://huggingface.co/S3ckn11g0r/CROWN-MOSS-Image-Edit-Anime2Real-1to1) | its own ("bespoke-lora-license", see the page) | NineCrowns (CROWN) |
| `moss/depth` | [thedeoxen/MOSS-Image-depth-control-lora](https://huggingface.co/thedeoxen/MOSS-Image-depth-control-lora) | Apache-2.0 | thedeoxen; from OpenMOSS-Team, MOSS-Image (authors: MOSI. AI) |
| `moss/edit-hq` | [akhaliq/MOSS-Image-Edit-HQ](https://huggingface.co/akhaliq/MOSS-Image-Edit-HQ) | Apache-2.0 | akhaliq; from OpenMOSS-Team, MOSS-Image (authors: MOSI. AI) |
| `moss/realism` | [Realism Enhancer](https://civitai.com/models/3023438), copy in [mossloras/moss-image-lora-archive](https://huggingface.co/mossloras/moss-image-lora-archive) | none named; the page allows any use | alcaitiff |
| `moss/skin` | [skin-tone slider](https://civitai.com/models/3056430), same archive | none named; the page allows any use | baowy |
| `moss/body-weight` | [Weight Slider](https://civitai.com/models/3009566), same archive | none named; the page allows any use | novarchibald174 |
| `moss/body-breast` | [Breast Size Slider](https://civitai.com/models/3011309), same archive | none named; the page allows pictures and generation services, no derivatives, no resale | This_Rock |
| `moss/body-waist` | [Waist slider](https://civitai.com/models/2777139), same archive | none named; the page allows pictures, generation services and derivatives, no resale | NoiseWriggler |
| `moss/body-hips` | [Bottom slider](https://civitai.com/models/3010764), same archive | none named; the page allows pictures, generation services and derivatives, no resale | NoiseWriggler |
| `moss/boldline` | [moss_boldline](https://civitai.com/models/3020444), same archive | none named; the page allows generation services and derivatives, no sale of pictures or of the file | OMCCOM |
| `moss/segment` | [mlx-community/sam3-8bit](https://huggingface.co/mlx-community/sam3-8bit), from [facebook/sam3](https://huggingface.co/facebook/sam3) | [SAM License](https://github.com/facebookresearch/sam3/blob/main/LICENSE) | Meta Platforms, Inc. and Meta Platforms Ireland Limited |
| `moss/pose` | [open-mmlab/mmpose](https://github.com/open-mmlab/mmpose) | Apache-2.0 | "Copyright 2018-2020 Open-MMLab. All rights reserved." |
| `moss/fill` | [AEmotionStudio/lama-inpainting](https://huggingface.co/AEmotionStudio/lama-inpainting) | Apache-2.0 | "Copyright (c) 2021 Samsung Research" |
| `qwen/edit` | [mflux-community/qwen-image-2-1-turbo-mflux-q8](https://huggingface.co/mflux-community/qwen-image-2-1-turbo-mflux-q8), from [Qwen/Qwen-Image-2.1-Turbo](https://huggingface.co/Qwen/Qwen-Image-2.1-Turbo) | [Qwen Research License](https://huggingface.co/Qwen/Qwen-Image-2.1-Turbo/blob/main/LICENSE), **non-commercial** | "Copyright (c) 2026 Hangzhou Tongyi Laboratory Technology Co., Ltd. All Rights Reserved." |
| `qwen/upscale` | [nagadomi/nunif](https://github.com/nagadomi/nunif) | MIT | "Copyright (C) 2019-2023 nagadomi" |
| `outpaint/klein` | [black-forest-labs/FLUX.2-klein-4B](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B) | Apache-2.0 | Black Forest Labs |
| `outpaint/lora` | [fal/flux-2-klein-4B-outpaint-lora](https://huggingface.co/fal/flux-2-klein-4B-outpaint-lora) | Apache-2.0 | fal, made by ilkerzgi; from Black Forest Labs' model |
| `matte/anime-seg` | [skytnt/anime-seg](https://huggingface.co/skytnt/anime-seg) | Apache-2.0 | SkyTNT |
| `zit/main` | [mflux-community/z-image-turbo-mflux-q8](https://huggingface.co/mflux-community/z-image-turbo-mflux-q8), from [Tongyi-MAI/Z-Image-Turbo](https://huggingface.co/Tongyi-MAI/Z-Image-Turbo) | Apache-2.0 | Tongyi-MAI (authors: Z-Image Team) |
| `anima/main`, `anima/aesthetic` | [mflux-community/anima-turbo-mflux-q8](https://huggingface.co/mflux-community/anima-turbo-mflux-q8), [mflux-community/anima-aesthetic-mflux-q8](https://huggingface.co/mflux-community/anima-aesthetic-mflux-q8), from [circlestone-labs/Anima](https://huggingface.co/circlestone-labs/Anima) | [CircleStone Labs Non-Commercial License](https://huggingface.co/circlestone-labs/Anima/blob/main/LICENSE.md), **non-commercial**; and the NVIDIA Open Model License of its base | "Copyright CircleStone Labs LLC."; base Cosmos-Predict2: NVIDIA |

## Apache License 2.0

```text
                                 Apache License
                           Version 2.0, January 2004
                        http://www.apache.org/licenses/

   TERMS AND CONDITIONS FOR USE, REPRODUCTION, AND DISTRIBUTION

   1. Definitions.

      "License" shall mean the terms and conditions for use, reproduction,
      and distribution as defined by Sections 1 through 9 of this document.

      "Licensor" shall mean the copyright owner or entity authorized by
      the copyright owner that is granting the License.

      "Legal Entity" shall mean the union of the acting entity and all
      other entities that control, are controlled by, or are under common
      control with that entity. For the purposes of this definition,
      "control" means (i) the power, direct or indirect, to cause the
      direction or management of such entity, whether by contract or
      otherwise, or (ii) ownership of fifty percent (50%) or more of the
      outstanding shares, or (iii) beneficial ownership of such entity.

      "You" (or "Your") shall mean an individual or Legal Entity
      exercising permissions granted by this License.

      "Source" form shall mean the preferred form for making modifications,
      including but not limited to software source code, documentation
      source, and configuration files.

      "Object" form shall mean any form resulting from mechanical
      transformation or translation of a Source form, including but
      not limited to compiled object code, generated documentation,
      and conversions to other media types.

      "Work" shall mean the work of authorship, whether in Source or
      Object form, made available under the License, as indicated by a
      copyright notice that is included in or attached to the work
      (an example is provided in the Appendix below).

      "Derivative Works" shall mean any work, whether in Source or Object
      form, that is based on (or derived from) the Work and for which the
      editorial revisions, annotations, elaborations, or other modifications
      represent, as a whole, an original work of authorship. For the purposes
      of this License, Derivative Works shall not include works that remain
      separable from, or merely link (or bind by name) to the interfaces of,
      the Work and Derivative Works thereof.

      "Contribution" shall mean any work of authorship, including
      the original version of the Work and any modifications or additions
      to that Work or Derivative Works thereof, that is intentionally
      submitted to Licensor for inclusion in the Work by the copyright owner
      or by an individual or Legal Entity authorized to submit on behalf of
      the copyright owner. For the purposes of this definition, "submitted"
      means any form of electronic, verbal, or written communication sent
      to the Licensor or its representatives, including but not limited to
      communication on electronic mailing lists, source code control systems,
      and issue tracking systems that are managed by, or on behalf of, the
      Licensor for the purpose of discussing and improving the Work, but
      excluding communication that is conspicuously marked or otherwise
      designated in writing by the copyright owner as "Not a Contribution."

      "Contributor" shall mean Licensor and any individual or Legal Entity
      on behalf of whom a Contribution has been received by Licensor and
      subsequently incorporated within the Work.

   2. Grant of Copyright License. Subject to the terms and conditions of
      this License, each Contributor hereby grants to You a perpetual,
      worldwide, non-exclusive, no-charge, royalty-free, irrevocable
      copyright license to reproduce, prepare Derivative Works of,
      publicly display, publicly perform, sublicense, and distribute the
      Work and such Derivative Works in Source or Object form.

   3. Grant of Patent License. Subject to the terms and conditions of
      this License, each Contributor hereby grants to You a perpetual,
      worldwide, non-exclusive, no-charge, royalty-free, irrevocable
      (except as stated in this section) patent license to make, have made,
      use, offer to sell, sell, import, and otherwise transfer the Work,
      where such license applies only to those patent claims licensable
      by such Contributor that are necessarily infringed by their
      Contribution(s) alone or by combination of their Contribution(s)
      with the Work to which such Contribution(s) was submitted. If You
      institute patent litigation against any entity (including a
      cross-claim or counterclaim in a lawsuit) alleging that the Work
      or a Contribution incorporated within the Work constitutes direct
      or contributory patent infringement, then any patent licenses
      granted to You under this License for that Work shall terminate
      as of the date such litigation is filed.

   4. Redistribution. You may reproduce and distribute copies of the
      Work or Derivative Works thereof in any medium, with or without
      modifications, and in Source or Object form, provided that You
      meet the following conditions:

      (a) You must give any other recipients of the Work or
          Derivative Works a copy of this License; and

      (b) You must cause any modified files to carry prominent notices
          stating that You changed the files; and

      (c) You must retain, in the Source form of any Derivative Works
          that You distribute, all copyright, patent, trademark, and
          attribution notices from the Source form of the Work,
          excluding those notices that do not pertain to any part of
          the Derivative Works; and

      (d) If the Work includes a "NOTICE" text file as part of its
          distribution, then any Derivative Works that You distribute must
          include a readable copy of the attribution notices contained
          within such NOTICE file, excluding those notices that do not
          pertain to any part of the Derivative Works, in at least one
          of the following places: within a NOTICE text file distributed
          as part of the Derivative Works; within the Source form or
          documentation, if provided along with the Derivative Works; or,
          within a display generated by the Derivative Works, if and
          wherever such third-party notices normally appear. The contents
          of the NOTICE file are for informational purposes only and
          do not modify the License. You may add Your own attribution
          notices within Derivative Works that You distribute, alongside
          or as an addendum to the NOTICE text from the Work, provided
          that such additional attribution notices cannot be construed
          as modifying the License.

      You may add Your own copyright statement to Your modifications and
      may provide additional or different license terms and conditions
      for use, reproduction, or distribution of Your modifications, or
      for any such Derivative Works as a whole, provided Your use,
      reproduction, and distribution of the Work otherwise complies with
      the conditions stated in this License.

   5. Submission of Contributions. Unless You explicitly state otherwise,
      any Contribution intentionally submitted for inclusion in the Work
      by You to the Licensor shall be under the terms and conditions of
      this License, without any additional terms or conditions.
      Notwithstanding the above, nothing herein shall supersede or modify
      the terms of any separate license agreement you may have executed
      with Licensor regarding such Contributions.

   6. Trademarks. This License does not grant permission to use the trade
      names, trademarks, service marks, or product names of the Licensor,
      except as required for reasonable and customary use in describing the
      origin of the Work and reproducing the content of the NOTICE file.

   7. Disclaimer of Warranty. Unless required by applicable law or
      agreed to in writing, Licensor provides the Work (and each
      Contributor provides its Contributions) on an "AS IS" BASIS,
      WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or
      implied, including, without limitation, any warranties or conditions
      of TITLE, NON-INFRINGEMENT, MERCHANTABILITY, or FITNESS FOR A
      PARTICULAR PURPOSE. You are solely responsible for determining the
      appropriateness of using or redistributing the Work and assume any
      risks associated with Your exercise of permissions under this License.

   8. Limitation of Liability. In no event and under no legal theory,
      whether in tort (including negligence), contract, or otherwise,
      unless required by applicable law (such as deliberate and grossly
      negligent acts) or agreed to in writing, shall any Contributor be
      liable to You for damages, including any direct, indirect, special,
      incidental, or consequential damages of any character arising as a
      result of this License or out of the use or inability to use the
      Work (including but not limited to damages for loss of goodwill,
      work stoppage, computer failure or malfunction, or any and all
      other commercial damages or losses), even if such Contributor
      has been advised of the possibility of such damages.

   9. Accepting Warranty or Additional Liability. While redistributing
      the Work or Derivative Works thereof, You may choose to offer,
      and charge a fee for, acceptance of support, warranty, indemnity,
      or other liability obligations and/or rights consistent with this
      License. However, in accepting such obligations, You may act only
      on Your own behalf and on Your sole responsibility, not on behalf
      of any other Contributor, and only if You agree to indemnify,
      defend, and hold each Contributor harmless for any liability
      incurred by, or claims asserted against, such Contributor by reason
      of your accepting any such warranty or additional liability.

   END OF TERMS AND CONDITIONS

   APPENDIX: How to apply the Apache License to your work.

      To apply the Apache License to your work, attach the following
      boilerplate notice, with the fields enclosed by brackets "[]"
      replaced with your own identifying information. (Don't include
      the brackets!)  The text should be enclosed in the appropriate
      comment syntax for the file format. We also recommend that a
      file or class name and description of purpose be included on the
      same "printed page" as the copyright notice for easier
      identification within third-party archives.

   Copyright [yyyy] [name of copyright owner]

   Licensed under the Apache License, Version 2.0 (the "License");
   you may not use this file except in compliance with the License.
   You may obtain a copy of the License at

       http://www.apache.org/licenses/LICENSE-2.0

   Unless required by applicable law or agreed to in writing, software
   distributed under the License is distributed on an "AS IS" BASIS,
   WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
   See the License for the specific language governing permissions and
   limitations under the License.
```
