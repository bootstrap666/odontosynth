import cv2 as cv

def draw_boxes(image, teeth):

    canvas = image.copy()

    for tooth in teeth:

        x, y, w, h = tooth.bbox

        cv.rectangle(
            canvas,
            (int(x), int(y)),
            (int(x+w), int(y+h)),
            255,
            2
        )

        cx = int(x + w/2)
        cy = int(y + h/2)

        cv.putText(
            canvas,
            str(tooth.fdi),
            (cx, cy),
            cv.FONT_HERSHEY_SIMPLEX,
            0.5,
            255,
            1,
            cv.LINE_AA
        )

    return canvas

def draw_polygons(image, teeth):

    canvas = image.copy()

    for tooth in teeth:

        cv.polylines(
            canvas,
            [tooth.polygon],
            isClosed=True,
            color=255,
            thickness=2
        )

    return canvas