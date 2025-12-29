#!/usr/bin/env python3
"""
Batch Image to OBJ Converter using TRELLIS.2

This script loads images from a folder and converts them to 3D meshes saved as OBJ files.

Usage:
    python batch_image_to_obj.py --input_folder /path/to/images --output_folder /path/to/output
"""

import os
os.environ['OPENCV_IO_ENABLE_OPENEXR'] = '1'
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import argparse
import sys
from pathlib import Path
from PIL import Image
import torch
import trimesh
import numpy as np

from trellis2.pipelines import Trellis2ImageTo3DPipeline


# Supported image extensions
IMAGE_EXTENSIONS = {'.png', '.jpg', '.jpeg', '.webp', '.bmp', '.gif', '.tiff', '.tif'}


def get_image_files(folder_path: str) -> list:
    """Get all image files from a folder."""
    folder = Path(folder_path)
    if not folder.exists():
        raise ValueError(f"Input folder does not exist: {folder_path}")

    image_files = []
    for ext in IMAGE_EXTENSIONS:
        image_files.extend(folder.glob(f"*{ext}"))
        image_files.extend(folder.glob(f"*{ext.upper()}"))

    return sorted(set(image_files))


def mesh_to_obj(mesh, output_path: str, include_vertex_colors: bool = True):
    """
    Save a TRELLIS mesh as an OBJ file.

    Args:
        mesh: MeshWithVoxel object from TRELLIS pipeline
        output_path: Path to save the OBJ file
        include_vertex_colors: Whether to include vertex colors (sampled from voxel attrs)
    """
    vertices = mesh.vertices.cpu().numpy()
    faces = mesh.faces.cpu().numpy()

    # Create trimesh object
    if include_vertex_colors and hasattr(mesh, 'attrs') and mesh.attrs is not None:
        try:
            # Query vertex colors from the voxel attributes
            vertex_attrs = mesh.query_vertex_attrs().cpu().numpy()

            # Extract base color (RGB) from layout
            if hasattr(mesh, 'layout') and 'base_color' in mesh.layout:
                base_color_slice = mesh.layout['base_color']
                colors = vertex_attrs[:, base_color_slice]

                # Clamp to [0, 1] and convert to uint8
                colors = np.clip(colors, 0, 1)

                # Add alpha channel if not present
                if colors.shape[1] == 3:
                    alpha = np.ones((colors.shape[0], 1), dtype=np.float32)
                    colors = np.concatenate([colors, alpha], axis=1)

                colors = (colors * 255).astype(np.uint8)

                tri_mesh = trimesh.Trimesh(
                    vertices=vertices,
                    faces=faces,
                    vertex_colors=colors
                )
            else:
                tri_mesh = trimesh.Trimesh(vertices=vertices, faces=faces)
        except Exception as e:
            print(f"  Warning: Could not extract vertex colors: {e}")
            tri_mesh = trimesh.Trimesh(vertices=vertices, faces=faces)
    else:
        tri_mesh = trimesh.Trimesh(vertices=vertices, faces=faces)

    # Export to OBJ
    tri_mesh.export(output_path, file_type='obj')


def process_images(
    input_folder: str,
    output_folder: str,
    model_path: str = "microsoft/TRELLIS.2-4B",
    pipeline_type: str = "1024_cascade",
    simplify_target: int = 1000000,
    include_vertex_colors: bool = True,
    device: str = "cuda"
):
    """
    Process all images in a folder and save as OBJ files.

    Args:
        input_folder: Path to folder containing input images
        output_folder: Path to folder for saving OBJ files
        model_path: HuggingFace model path or local path
        pipeline_type: Pipeline type ("512", "1024", "1024_cascade", "1536_cascade")
        simplify_target: Target polygon count for mesh simplification
        include_vertex_colors: Whether to include vertex colors in OBJ
        device: Device to run on ("cuda" or "cpu")
    """
    # Get image files
    image_files = get_image_files(input_folder)
    if not image_files:
        print(f"No image files found in {input_folder}")
        return

    print(f"Found {len(image_files)} images to process")

    # Create output folder
    output_path = Path(output_folder)
    output_path.mkdir(parents=True, exist_ok=True)

    # Load pipeline
    print(f"Loading TRELLIS pipeline from {model_path}...")
    pipeline = Trellis2ImageTo3DPipeline.from_pretrained(model_path)

    if device == "cuda" and torch.cuda.is_available():
        pipeline.cuda()
    else:
        if device == "cuda":
            print("Warning: CUDA not available, using CPU (this will be slow)")
        pipeline.cpu()

    print(f"Pipeline loaded. Using pipeline type: {pipeline_type}")

    # Process each image
    successful = 0
    failed = 0

    for i, image_path in enumerate(image_files, 1):
        image_name = image_path.stem
        output_obj_path = output_path / f"{image_name}.obj"

        print(f"\n[{i}/{len(image_files)}] Processing: {image_path.name}")

        try:
            # Load image
            image = Image.open(image_path)

            # Convert to RGB if necessary
            if image.mode not in ['RGB', 'RGBA']:
                image = image.convert('RGB')

            # Run pipeline
            print(f"  Generating 3D mesh...")
            meshes = pipeline.run(
                image,
                pipeline_type=pipeline_type,
            )

            if not meshes:
                print(f"  Error: No mesh generated for {image_path.name}")
                failed += 1
                continue

            mesh = meshes[0]

            # Simplify mesh if needed
            if simplify_target > 0 and mesh.faces.shape[0] > simplify_target:
                print(f"  Simplifying mesh from {mesh.faces.shape[0]} to {simplify_target} faces...")
                mesh.simplify(simplify_target)

            # Save as OBJ
            print(f"  Saving to: {output_obj_path}")
            mesh_to_obj(mesh, str(output_obj_path), include_vertex_colors=include_vertex_colors)

            print(f"  Done! Vertices: {mesh.vertices.shape[0]}, Faces: {mesh.faces.shape[0]}")
            successful += 1

            # Clear CUDA cache to prevent memory buildup
            if device == "cuda":
                torch.cuda.empty_cache()

        except Exception as e:
            print(f"  Error processing {image_path.name}: {e}")
            failed += 1
            continue

    print(f"\n{'='*50}")
    print(f"Processing complete!")
    print(f"  Successful: {successful}")
    print(f"  Failed: {failed}")
    print(f"  Output folder: {output_folder}")


def main():
    parser = argparse.ArgumentParser(
        description="Batch convert images to 3D OBJ meshes using TRELLIS.2",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    # Basic usage
    python batch_image_to_obj.py -i ./images -o ./meshes

    # High quality with cascade pipeline
    python batch_image_to_obj.py -i ./images -o ./meshes --pipeline 1536_cascade

    # Lower poly count for faster processing
    python batch_image_to_obj.py -i ./images -o ./meshes --simplify 100000

    # Without vertex colors
    python batch_image_to_obj.py -i ./images -o ./meshes --no-colors
        """
    )

    parser.add_argument(
        "-i", "--input_folder",
        required=True,
        help="Path to folder containing input images"
    )

    parser.add_argument(
        "-o", "--output_folder",
        required=True,
        help="Path to folder for saving OBJ files"
    )

    parser.add_argument(
        "-m", "--model",
        default="microsoft/TRELLIS.2-4B",
        help="HuggingFace model path or local path (default: microsoft/TRELLIS.2-4B)"
    )

    parser.add_argument(
        "-p", "--pipeline",
        default="1024_cascade",
        choices=["512", "1024", "1024_cascade", "1536_cascade"],
        help="Pipeline type for generation quality (default: 1024_cascade)"
    )

    parser.add_argument(
        "-s", "--simplify",
        type=int,
        default=1000000,
        help="Target face count for mesh simplification. Set to 0 to disable (default: 1000000)"
    )

    parser.add_argument(
        "--no-colors",
        action="store_true",
        help="Don't include vertex colors in OBJ output"
    )

    parser.add_argument(
        "--cpu",
        action="store_true",
        help="Force CPU mode (slower but works without GPU)"
    )

    args = parser.parse_args()

    device = "cpu" if args.cpu else "cuda"

    process_images(
        input_folder=args.input_folder,
        output_folder=args.output_folder,
        model_path=args.model,
        pipeline_type=args.pipeline,
        simplify_target=args.simplify,
        include_vertex_colors=not args.no_colors,
        device=device
    )


if __name__ == "__main__":
    main()
