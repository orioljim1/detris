<h1 align="center">Deformable Triangle Splatting</h1>
<h3 align="center">Flexible Primitives for Real-Time Radiance Field Rendering</h3>

<p align="center">
  Oriol Jiménez-Ayguadé &nbsp;·&nbsp; Antonio Agudo
</p>
<p align="center">
  Institut de Robòtica i Informàtica Industrial, CSIC-UPC, Barcelona
</p>
<p align="center"><b>ECCV 2026</b></p>

<p align="center">
  <a href="https://orioljim1.github.io/detris/">Project Page</a> &nbsp;|&nbsp;
  <a href="https://arxiv.org/abs/2607.22446">arXiv</a> &nbsp;|&nbsp;
  <a href="https://arxiv.org/pdf/2607.22446">Paper</a>
</p>

---

**Deformable Triangle Splatting (DETRIS)** augments each triangle primitive with **K learnable control points per edge**, each a single scalar displacement that shifts the boundary inward or outward — enabling **non-convex** shape representation while preserving the three base vertices that define the 3D plane. All boundary deformations and per-pixel distance computations are performed in the triangle's **barycentric coordinate frame**, making the learned shape strictly **view-independent**. A winding-number test classifies pixels as inside/outside, and a smooth distance-based window controlled by learnable sharpness and corner smoothness produces the opacity. DETRIS outperforms recent non-volumetric primitives in visual quality and versatility while remaining competitive in rendering speed.

## Code

Code and pretrained models will be released here soon.

## Citation

```bibtex
@inproceedings{JimenezAgudo2026Deformable,
  title     = {Deformable Triangle Splatting: Flexible Primitives for Real-Time Radiance Field Rendering},
  author    = {Jiménez-Ayguadé, Oriol and Agudo, Antonio},
  booktitle = {European Conference on Computer Vision (ECCV)},
  year      = {2026},
}
```
