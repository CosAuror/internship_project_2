import puppeteer from 'puppeteer-core';
import path from 'path';
import fs from 'fs';
import { fileURLToPath } from 'url';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

async function run() {
  console.log('Запуск Chrome headless...');
  const browser = await puppeteer.launch({
    executablePath: 'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe',
    headless: 'new',
    args: ['--no-sandbox', '--disable-setuid-sandbox', '--window-size=1280,900']
  });

  try {
    const page = await browser.newPage();
    await page.setViewport({ width: 1280, height: 900 });

    console.log('Переход на http://localhost:5173...');
    await page.goto('http://localhost:5173', { waitUntil: 'networkidle0', timeout: 30000 });

    // Находим тестовое изображение
    const testImage = path.resolve(__dirname, '..', '..', 'ml', 'datasets', 'coco128', 'images', 'train', '000000000009.jpg');
    console.log('Выбираем изображение:', testImage);

    // Загружаем файл в скрытый input[type=file]
    const inputHandle = await page.$('input[type="file"]');
    if (!inputHandle) {
      throw new Error('input[type=file] не найден на странице!');
    }
    await inputHandle.uploadFile(testImage);
    console.log('Файл передан в input...');

    // Ждем обновления состояния (появление превью и активации кнопки)
    await page.waitForSelector('.preview-area', { timeout: 10000 });
    console.log('Превью отображено.');

    // Нажимаем кнопку "Распознать"
    const predictBtn = await page.waitForSelector('.predict-btn:not(:disabled)', { timeout: 10000 });
    console.log('Нажимаем кнопку "Распознать"...');
    await predictBtn.click();

    // Ждем завершения инференса: появления canvas с рамками и боковой панели
    console.log('Ожидаем результат детекции от бэкенда...');
    await page.waitForSelector('canvas.detection-canvas', { timeout: 30000 });
    await page.waitForSelector('.side-panel', { timeout: 10000 });

    // Даем 1 секунду для отрисовки всех bbox на canvas
    await new Promise(r => setTimeout(r, 1500));

    // Скриншот
    const screenshotPath = path.resolve(__dirname, '..', '..', 'docs', 'ui_screenshot.png');
    await page.screenshot({ path: screenshotPath, fullPage: true });
    console.log('✓ Скриншот успешно сохранен:', screenshotPath);

  } finally {
    await browser.close();
    console.log('Браузер закрыт.');
  }
}

run().catch(err => {
  console.error('Ошибка в take_screenshot:', err);
  process.exit(1);
});
