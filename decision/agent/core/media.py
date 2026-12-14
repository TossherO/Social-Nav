"""Image encoding shared by current attachments and saved visual references."""
import base64
import io
from PIL import Image, ImageDraw


def _number_people(picture, candidates):
    """Draw frame-local IDs in final display pixels, leaving reference crops untouched."""
    from decision.vlm.scene_inputs import font
    width, height = candidates['image_size']
    sx, sy = picture.width / width, picture.height / height
    draw = ImageDraw.Draw(picture)
    face = font(max(14, round(picture.width * .025)))
    boxes = []
    for person in candidates['candidates']:
        x, y, right, bottom = person['box']
        box = (round(x*sx), round(y*sy), round(right*sx), round(bottom*sy))
        draw.rectangle(box, outline='cyan', width=2)
        boxes.append((str(person['id']), box))

    labels = []
    for text, (x, y, right, bottom) in boxes:
        left, top, r, b = draw.textbbox((0, 0), text, font=face, stroke_width=2)
        w, h = r-left, b-top
        corners = [(x, y-h), (right-w, y-h), (x, y), (right-w, y), (x, bottom-h), (right-w, bottom-h)]
        options = [(max(0, min(a, picture.width-w)), max(0, min(b, picture.height-h))) for a, b in corners]

        def overlap(point):
            a, b = point
            return sum(max(0, min(a+w, x1)-max(a, x0)) * max(0, min(b+h, y1)-max(b, y0))
                       for x0, y0, x1, y1 in labels)

        a, b = min(options, key=overlap)
        labels.append((a, b, a+w, b+h))
        draw.text((a-left, b-top), text, font=face, fill='yellow', stroke_width=2, stroke_fill='black')


def image_part(data, size, format, *, preserve_png=False, follow_candidates=None):
    with Image.open(io.BytesIO(data)) as source:
        if (preserve_png and not follow_candidates and format=='PNG' and source.format=='PNG' and source.mode=='RGB'
                and max(source.size)<=size and not getattr(source,'is_animated',False)):
            return png_part(data)
        picture = source.convert('RGB')
        picture.thumbnail((size,size))
        if follow_candidates and follow_candidates['candidates']:
            _number_people(picture, follow_candidates)
        buffer = io.BytesIO()
        picture.save(buffer,format=format,**(dict(quality=80) if format=='JPEG' else {}))
    mime = 'jpeg' if format=='JPEG' else 'png'
    return dict(type='image_url',image_url=dict(url='data:image/'+mime+';base64,'+
                base64.b64encode(buffer.getvalue()).decode()))


def png_part(data):
    return dict(type='image_url',image_url=dict(url='data:image/png;base64,'+
                base64.b64encode(data).decode()))


def reference_url(data, size, encoding):
    """Encode an already verified historical image. Only the immutable URL is reusable."""
    part = png_part(data) if size is None else image_part(data, size, encoding)
    return part['image_url']['url']
