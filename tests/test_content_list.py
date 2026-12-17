import unittest

from magic_pdf.config.make_content_config import DropMode, MakeMode
from magic_pdf.config.ocr_content_type import BlockType, ContentType
from magic_pdf.dict2md.ocr_mkcontent import union_make


def image_page(*spans):
    body = {'type': BlockType.ImageBody, 'lines': [{'spans': list(spans)}]}
    image = {'type': BlockType.Image, 'blocks': [body]}
    return {'page_idx': 2, 'para_blocks': [image]}


def content_list(page):
    return union_make([page], MakeMode.STANDARD_FORMAT, DropMode.NONE, 'images')


class ImageDescriptionTest(unittest.TestCase):
    def test_description_is_separate_from_the_printed_caption(self):
        description = '折线在三月达到峰值'
        page = image_page({
            'type': ContentType.Image,
            'image_path': 'chart.jpg',
            'figure_desc': description,
        })
        caption = {'type': ContentType.Text, 'content': '图一'}
        page['para_blocks'][0]['blocks'].append({
            'type': BlockType.ImageCaption, 'lines': [{'spans': [caption]}],
        })

        markdown = union_make([page], MakeMode.MM_MD, DropMode.NONE, 'images')
        self.assertIn(f'![{description}](images/chart.jpg)', markdown)
        [item] = content_list(page)
        self.assertEqual(item['img_caption'], ['图一'])
        self.assertEqual(item['figure_desc'], description)
        self.assertEqual(item['page_idx'], 2)

    def test_no_description_preserves_existing_output(self):
        variations = ({}, {'figure_desc': ''}, {'figure_desc': '  '}, {'figure_desc': None})
        for extras in variations:
            with self.subTest(extras=extras):
                page = image_page({
                    'type': ContentType.Image, 'image_path': 'photo.jpg', **extras,
                })
                self.assertEqual(content_list(page), [{
                    'type': 'image', 'img_path': 'images/photo.jpg',
                    'img_caption': [], 'img_footnote': [], 'page_idx': 2,
                }])

    def test_description_belongs_to_the_selected_image(self):
        page = image_page(
            {'type': ContentType.Image, 'image_path': 'first.jpg',
             'figure_desc': '第一幅图'},
            {'type': ContentType.Image, 'image_path': 'second.jpg'},
            {'type': ContentType.Image, 'figure_desc': '无路径的图片'},
        )
        [item] = content_list(page)
        self.assertEqual(item['img_path'], 'images/second.jpg')
        self.assertNotIn('figure_desc', item)
