import os
import logging
import tempfile
import subprocess
import asyncio
from pathlib import Path

from faster_whisper import WhisperModel
from telegram import Update
from telegram.ext import (
    Application,
    MessageHandler,
    ContextTypes,
    filters,
)
from dotenv import load_dotenv

load_dotenv()
BOT_TOKEN = os.getenv("BOT_TOKEN")
WHISPER_MODEL = os.getenv("WHISPER_MODEL", "base")

logging.basicConfig(
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    level=logging.INFO,
)
logger = logging.getLogger(__name__)

logger.info("Загружаю модель Whisper '%s'...", WHISPER_MODEL)
model = WhisperModel(WHISPER_MODEL, device="cpu", compute_type="int8")
logger.info("Модель Whisper загружена.")

def extract_audio_to_wav(input_path: str, wav_path: str) -> None:
    cmd = [
        "ffmpeg", "-y",
        "-i", input_path,
        "-vn",          
        "-ar", "16000", 
        "-ac", "1",     
        "-f", "wav",
        wav_path,
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        logger.error("ffmpeg stderr: %s", result.stderr)
        raise RuntimeError(f"ffmpeg завершился с кодом {result.returncode}")

def transcribe_wav(wav_path: str) -> dict:
    segments, info = model.transcribe(wav_path, beam_size=5)
    text = " ".join(segment.text for segment in segments).strip()
    return {
        "text": text,
        "language": info.language,
    }

LANG_NAMES = {
    "ru": "🇷🇺 Русский",   "en": "🇬🇧 English",    "uk": "🇺🇦 Українська",
    "de": "🇩🇪 Deutsch",   "fr": "🇫🇷 Français",   "es": "🇪🇸 Español",
    "it": "🇮🇹 Italiano",  "pl": "🇵🇱 Polski",     "zh": "🇨🇳 中文",
    "ja": "🇯🇵 日本語",     "ko": "🇰🇷 한국어",      "pt": "🇧🇷 Português",
    "tr": "🇹🇷 Türkçe",    "ar": "🇸🇦 العربية",    "nl": "🇳🇱 Nederlands",
    "sv": "🇸🇪 Svenska",   "fi": "🇫🇮 Suomi",      "cs": "🇨🇿 Čeština",
}

def lang_label(code: str) -> str:
    return LANG_NAMES.get(code, f"{code.upper()}")

async def handle_audio_message(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    message = update.message

    if message.voice:
        file_id = message.voice.file_id
        input_ext = ".ogg"
    elif message.video_note:
        file_id = message.video_note.file_id
        input_ext = ".mp4"
    else:
        return

    sender = message.from_user
    sender_name = sender.full_name if sender else "Пользователь"
    logger.info("Получено сообщение от %s, file_id=%s", sender_name, file_id)

    status_msg = await message.reply_text("Распознаю...")

    with tempfile.TemporaryDirectory() as tmpdir:
        input_path = str(Path(tmpdir) / f"input{input_ext}")
        wav_path   = str(Path(tmpdir) / "audio.wav")

        try:
            tg_file = await context.bot.get_file(file_id)
            await tg_file.download_to_drive(input_path)

            await asyncio.get_event_loop().run_in_executor(
                None, extract_audio_to_wav, input_path, wav_path
            )

            result = await asyncio.get_event_loop().run_in_executor(
                None, transcribe_wav, wav_path
            )

            text      = result["text"]
            lang_code = result["language"]
            logger.info("Язык: %s | Текст: %s", lang_code, text)

            if not text:
                await status_msg.edit_text(
                    "Не удалось распознать речь — аудио пустое или слишком тихое."
                )
                return

            response = (
                f"{text}"
            )
            await status_msg.edit_text(response, parse_mode="Markdown")

        except RuntimeError as e:
            logger.error("Ошибка конвертации: %s", e)
            await status_msg.edit_text(
                "Не удалось обработать аудио. Убедитесь, что ffmpeg установлен."
            )
        except Exception as e:
            logger.exception("Неожиданная ошибка: %s", e)
            await status_msg.edit_text("Произошла ошибка. Попробуйте позже.")

def main() -> None:
    if not BOT_TOKEN:
        raise ValueError("Переменная окружения BOT_TOKEN не задана!")

    app = Application.builder().token(BOT_TOKEN).build()

    app.add_handler(MessageHandler(
        filters.VOICE | filters.VIDEO_NOTE,
        handle_audio_message,
    ))

    logger.info("Бот запущен. Нажмите Ctrl+C для остановки.")
    app.run_polling(allowed_updates=["message"])


if __name__ == "__main__":
    main()
