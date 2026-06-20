"""
OCR Engine v3 - Оптимизированный движок распознавания.
Использует:
- Tesseract для цифр и текста
- OpenCV для подсчёта палочек (дефекты)
- EasyOCR для смешанного текста
"""

import cv2
import numpy as np
import pytesseract
import easyocr
import re
from typing import Union, Dict, List
from concurrent.futures import ThreadPoolExecutor
from config import Config


class BananaOCREngine:
    """Движок OCR для распознавания бланков бананов"""
    
    def __init__(self):
        """Инициализировать движок"""
        # EasyOCR reader (кэшируется)
        self.easy_reader = None
        self.easy_reader_initialized = False
        
        # Tesseract конфиг для разных типов полей
        self.tesseract_config_digits = r'--psm 6 -c tessedit_char_whitelist=0123456789.-'
        self.tesseract_config_text = r'--psm 6'
        self.tesseract_config_defects = r'--psm 6 -c tessedit_char_whitelist=I|/-'
    
    def _init_easyocr(self):
        """Инициализировать EasyOCR (ленивая инициализация)"""
        if not self.easy_reader_initialized:
            print("🔄 Инициализирую EasyOCR (первый запуск ~30 сек)...")
            self.easy_reader = easyocr.Reader(['en', 'ru'], gpu=False)
            self.easy_reader_initialized = True
    
    def recognize_cell(self, cell_image: np.ndarray, field_type: str) -> str:
        """
        Распознать содержимое ячейки
        
        Args:
            cell_image: Изображение ячейки (numpy array)
            field_type: Тип поля ('grower_code', 'clusters', 'fingers', 'color',
                                'pulp_cond', 'pulp_temp', 'weight', 'defect_count', 'notes')
        
        Returns:
            Распознанный текст/число
        """
        
        if cell_image is None or cell_image.size == 0:
            return ''
        
        # Пропустить пустые ячейки (белые)
        if self._is_empty_cell(cell_image):
            return ''
        
        # Проверить на ditto-маркеры
        ditto = self._check_ditto_markers(cell_image)
        if ditto:
            return '-//-'
        
        if field_type == 'defect_count':
            # Подсчитать палочки
            count = self.count_defect_marks(cell_image)
            return str(count) if count > 0 else ''
        
        elif field_type in ['clusters', 'fingers', 'weight', 'pulp_temp']:
            # Цифры - Tesseract точнее
            text = pytesseract.image_to_string(cell_image, config=self.tesseract_config_digits)
            return self._parse_numeric(text)
        
        elif field_type in ['color', 'pulp_cond']:
            # Может быть текст или цифры
            text = pytesseract.image_to_string(cell_image, config=self.tesseract_config_text)
            return text.strip()
        
        elif field_type == 'grower_code':
            # Смешанный текст (буквы + цифры)
            return self._recognize_mixed_text(cell_image)
        
        elif field_type == 'notes_adds':
            # Свободный текст
            return self._recognize_mixed_text(cell_image)
        
        else:
            return ''
    
    def count_defect_marks(self, cell_image: np.ndarray) -> int:
        """
        Подсчитать вертикальные палочки (I, II, III, IIII) в ячейке дефекта.
        
        Returns:
            0-4 (количество палочек)
        """
        
        if cell_image is None or cell_image.size == 0:
            return 0
        
        # Шаг 1: Преобразовать в серый
        if len(cell_image.shape) == 3:
            gray = cv2.cvtColor(cell_image, cv2.COLOR_BGR2GRAY)
        else:
            gray = cell_image.copy()
        
        # Шаг 2: Адаптивный threshold для рукописи
        binary = cv2.adaptiveThreshold(
            gray, 255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            blockSize=11,
            C=2
        )
        
        # Шаг 3: Инвертировать (палочки станут белыми)
        binary = cv2.bitwise_not(binary)
        
        # Шаг 4: Морфология - усилить вертикальные линии
        kernel_vertical = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 10))
        dilated = cv2.dilate(binary, kernel_vertical, iterations=2)
        
        # Шаг 5: Найти контуры
        contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if not contours:
            return 0
        
        # Шаг 6: Фильтровать вертикальные линии
        vertical_lines = []
        
        for cnt in contours:
            x, y, w, h = cv2.boundingRect(cnt)
            area = cv2.contourArea(cnt)
            
            # Критерии палочки:
            # - Высота >= 10px (не шум)
            # - Ширина <= 6px (вертикальная)
            # - Высота > 2 * ширина (вертикальная)
            # - Площадь > 30 (не мусор)
            
            if h >= 10 and w <= 6 and h > 2 * w and area > 30:
                mid_x = x + w // 2
                vertical_lines.append({
                    'x': mid_x,
                    'y': y,
                    'h': h,
                    'w': w,
                    'area': area
                })
        
        if not vertical_lines:
            return 0
        
        # Шаг 7: Группировка палочек (близкие по X = одна группа)
        vertical_lines.sort(key=lambda v: v['x'])
        groups = []
        current_group = [vertical_lines[0]]
        
        for line in vertical_lines[1:]:
            # Если расстояние < 12px и высоты примерно одинаковые
            if (line['x'] - current_group[-1]['x'] < 12 and
                abs(line['h'] - current_group[-1]['h']) < 5):
                current_group.append(line)
            else:
                groups.append(current_group)
                current_group = [line]
        
        groups.append(current_group)
        
        # Шаг 8: Считаем группы палочек
        stick_count = len(groups)
        
        # Макс 4 палочки (IIII = 4+)
        return min(stick_count, 4)
    
    def _is_empty_cell(self, cell_image: np.ndarray, threshold: float = 0.95) -> bool:
        """Проверить, пустая ли ячейка (почти белая)"""
        if cell_image is None or cell_image.size == 0:
            return True
        
        gray = cv2.cvtColor(cell_image, cv2.COLOR_BGR2GRAY) if len(cell_image.shape) == 3 else cell_image
        
        # Если >95% пикселей близко к белому (>240)
        white_pixels = np.sum(gray > 240)
        total_pixels = gray.size
        
        return white_pixels / total_pixels > threshold
    
    def _check_ditto_markers(self, cell_image: np.ndarray) -> bool:
        """Проверить на ditto-маркеры (-//--, '', --)"""
        if cell_image is None or cell_image.size == 0:
            return False
        
        # Попытаться распознать текст
        try:
            text = pytesseract.image_to_string(cell_image, config=self.tesseract_config_text)
            text = text.strip().lower()
            
            # Ditto-маркеры
            ditto_patterns = [
                '//',
                '--',
                "''",
                '″',  # Двойной штрих
                '∥',
            ]
            
            for pattern in ditto_patterns:
                if pattern in text:
                    return True
            
            # Если только символы (без букв)
            if re.match(r'^[\-/\'\s]*$', text):
                return True
            
        except:
            pass
        
        return False
    
    def _parse_numeric(self, text: str) -> str:
        """Извлечь первое число из текста"""
        # Найти числа и точку/запятую
        matches = re.findall(r'\d+\.?\d*', text.strip())
        return matches[0] if matches else ''
    
    def _recognize_mixed_text(self, cell_image: np.ndarray) -> str:
        """Распознать смешанный текст (буквы + цифры)"""
        
        # Сначала пробуем Tesseract (быстрее)
        text = pytesseract.image_to_string(cell_image, config=self.tesseract_config_text)
        text = text.strip()
        
        if text and len(text) > 2:  # Если есть хоть что-то
            return text
        
        # Если Tesseract не помог - используем EasyOCR
        self._init_easyocr()
        try:
            results = self.easy_reader.readtext(cell_image, detail=0)
            text = ''.join(results)
            return text.strip()
        except:
            return ''
    
    def batch_recognize(self, cells: Dict[tuple, np.ndarray], 
                       field_types: Dict[tuple, str], 
                       num_workers: int = 4) -> Dict[tuple, str]:
        """
        Распознать несколько ячеек параллельно
        
        Args:
            cells: {(container, row, col): image}
            field_types: {(container, row, col): field_type}
            num_workers: Количество потоков
        
        Returns:
            {(container, row, col): recognized_text}
        """
        
        results = {}
        
        with ThreadPoolExecutor(max_workers=num_workers) as executor:
            futures = {}
            
            for key, cell_image in cells.items():
                field_type = field_types.get(key, 'text')
                future = executor.submit(self.recognize_cell, cell_image, field_type)
                futures[key] = future
            
            for key, future in futures.items():
                try:
                    results[key] = future.result(timeout=10)
                except Exception as e:
                    print(f"⚠️ Ошибка OCR для {key}: {e}")
                    results[key] = ''
        
        return results


if __name__ == '__main__':
    # Тест
    engine = BananaOCREngine()
    
    # Создать тестовое изображение с палочками
    test_image = np.ones((50, 50, 3), dtype=np.uint8) * 255
    cv2.line(test_image, (15, 10), (15, 40), (0, 0, 0), 2)
    cv2.line(test_image, (25, 10), (25, 40), (0, 0, 0), 2)
    cv2.line(test_image, (35, 10), (35, 40), (0, 0, 0), 2)
    
    count = engine.count_defect_marks(test_image)
    print(f"Подсчитано палочек: {count} (ожидалось: 3)")
    
    print("✅ OCR Engine готов!")
