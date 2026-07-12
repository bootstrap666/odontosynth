import cv2 as cv
from odontosynth.dataset import DentexDataset
from odontosynth.config import DENTEX_ROOT
from odontosynth.visualization import draw_boxes, draw_polygons

def main():

    dataset = DentexDataset(DENTEX_ROOT)

    print("Dentex")
    print("----------------")
    print(f"Images: {len(dataset)}")
    print(f"Annotations: {dataset.n_annotations}")
    print("Primeiros IDs:")
    print(list(dataset.images_by_id.keys())[:10])

    #
    # Só para testar
    #
    first_image_id = dataset.first_image_id()

    image = dataset.get_image_info(first_image_id)

    print()
    print("Primeira imagem")
    print(image)

    img = dataset.load_image_by_id(first_image_id)

    teeth = dataset.get_teeth_by_image(first_image_id)

    canvas = draw_boxes(img, teeth)

    cv.imshow("Gepas mula",canvas)
    cv.waitKey(0)

    cv.destroyAllWindows()

if __name__ == "__main__":
    main()