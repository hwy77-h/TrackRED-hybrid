# RVENet-MedSAM2 annotation inspection

## Local files

- Zip: `G:\MedSAM2-research\datasets\RVENet-MedSAM2\Annotations-MedSAM2.zip`
- Extracted directory: `G:\MedSAM2-research\datasets\RVENet-MedSAM2\Annotations-MedSAM2`
- Extracted sequences: 1772
- Extracted PNG files: 247169
- File extensions found: `.png` masks and the original `.zip` only. No raw DICOM/video/image frames were included.

## Mask format

Sampled masks are 8-bit PNG label maps, not binary masks.

- Common shapes include `300 x 400` and `354 x 508`.
- Pixel values observed: `0, 1, 2, 3, 4, 5`.
- Values `1-5` appeared in all sampled frames.
- Label-value to anatomy mapping was not included in the downloaded archive, so it should be confirmed from RVENet documentation or the data provider before using class names in a paper.

## Practical conclusion

This download is useful as dense MedSAM2-generated annotation, but it is not sufficient by itself to run MedSAM2/Hybrid inference because original ultrasound frames are missing. To use RVENet as a second external dataset, we need to obtain the raw RVENet videos/DICOMs through the official RVENet access process, then pair them with these masks.

## Immediate next steps

1. Keep this annotation archive as the mask source.
2. Apply for RVENet raw videos/DICOMs.
3. After raw videos are obtained, build an RVENet manifest adapter that splits each multi-label PNG into five binary objects.
4. Until label mapping is confirmed, refer to objects as `label_1` to `label_5`, not anatomy names.
