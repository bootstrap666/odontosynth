from pathlib import Path
import json
from dataclasses import dataclass
import cv2 as cv
import numpy as np

@dataclass
class Tooth:

    image_id: int

    fdi: int

    bbox: np.ndarray

    polygon: np.ndarray

    area: float

@dataclass
class Patient:

    image_id: int

    image_path: Path

    teeth: list[Tooth]    


def dentex_to_fdi(quadrant, tooth):
    """
    quadrant : 0..3
    tooth    : 0..7
    """

    # Vamos confirmar depois se o mapeamento dos quadrantes está correto.
    quadrant_map = {
        0: 1,
        1: 2,
        2: 3,
        3: 4,
    }

    return quadrant_map[quadrant] * 10 + tooth + 1

from abc import ABC, abstractmethod

class DentalDataset(ABC):

    @abstractmethod
    def __len__(self):
        pass

    @abstractmethod
    def get_image_info(self, image_id):
        pass

    @abstractmethod
    def load_image_by_id(self, image_id):
        pass

    @abstractmethod
    def get_teeth_by_image(self, image_id):
        pass

    @abstractmethod
    def get_teeth_by_fdi(self, fdi):
        pass

class DentexDataset(DentalDataset):
    def __init__(self, root):
        self.root = Path(root)

        # Vamos descobrir o nome do JSON depois se precisar.
        self.annotation_file = (
            self.root / "train_quadrant_enumeration.json"
        )

        self.xray_dir = self.root / "xrays"

        with open(self.annotation_file, "r", encoding="utf-8") as f:
            self.coco = json.load(f)

        self.images = self.coco["images"]
        self.annotations = self.coco["annotations"]

        #
        # Índice das imagens
        #
        self.images_by_id = {
            image["id"]: image
            for image in self.images
        }

        #
        # Índice das anotações
        #
        self.teeth_by_image = {}
        self.teeth_by_fdi = {}

        for ann in self.annotations:

            # índice por imagem
            image_id = ann["image_id"]
            
            # índice por FDI
            fdi = dentex_to_fdi(
                ann["category_id_1"],
                ann["category_id_2"]
            )

            tooth = Tooth(
                image_id=image_id,
                fdi=fdi,
                bbox=np.asarray(ann["bbox"], dtype=np.float32),
                polygon=np.asarray(
                    ann["segmentation"][0],
                    dtype=np.int32
                ).reshape(-1, 2),
                area=ann["area"],
            )


            self.teeth_by_image.setdefault(image_id, []).append(tooth)

            self.teeth_by_fdi.setdefault(fdi, []).append(tooth)

    def __len__(self):
        return len(self.images)

    @property
    def n_annotations(self):
        return len(self.annotations)

    def get_image_info(self, image_id):
        return self.images_by_id[image_id]
    
    def get_teeth_by_image(self, image_id):
        return self.teeth_by_image.get(image_id, [])

    def get_teeth_by_fdi(self, fdi):
        return self.teeth_by_fdi.get(fdi, [])

    def first_image_id(self):
        return next(iter(self.images_by_id))
    
    def load_image_by_id(self, image_id):

        info = self.get_image_info(image_id)

        path = self.xray_dir / info["file_name"]

        image = cv.imread(str(path), cv.IMREAD_GRAYSCALE)

        if image is None:
            raise FileNotFoundError(f"Could not load {path}")

        return image
    
