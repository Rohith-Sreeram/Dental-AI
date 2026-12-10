from services.gemini_service import GeminiService


class LLMService:
    def __init__(self, config):
        self.config = config
        self.gemini_service = None
        self.gemini_status = "not_configured"
        self.gemini_error = None
        self.provider = None
        self.provider_status = "not_configured"
        self.provider_error = None
        self._initialize()

    @property
    def chat_model(self):
        return self.provider.chat_model if self.provider is not None else None

    @property
    def provider_name(self):
        return self.provider.provider_name if self.provider is not None else None

    def _value(self, name):
        if hasattr(self.config, name):
            return getattr(self.config, name)
        return self.config.get(name)

    def _init_gemini(self):
        try:
            service = GeminiService(
                self._value("GEMINI_MODEL"),
                self._value("GEMINI_API_KEY"),
            ).initialize()
            self.gemini_service = service
            self.gemini_status = "available"
            self.gemini_error = None
            print(f"Using Gemini API ({service.model})")
            return service
        except Exception as exc:
            self.gemini_service = None
            self.gemini_status = "unavailable"
            self.gemini_error = str(exc) or type(exc).__name__
            print("Gemini API unavailable (using rule-based fallback):", self.gemini_error)
            return None

    def _initialize(self):
        gemini = self._init_gemini()
        if gemini is not None:
            self.provider = gemini
            self.provider_status = "available"
            self.provider_error = None
        else:
            self.provider = None
            self.provider_status = "unavailable"
            self.provider_error = self.gemini_error

    def available_providers(self):
        return [self.gemini_service] if self.gemini_service is not None else []

    def status_details(self):
        return {
            "gemini": {
                "status": self.gemini_status,
                "model": self._value("GEMINI_MODEL"),
                "error": self.gemini_error,
            }
        }
