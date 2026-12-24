"""
Configuration Management for Third Wheel Backend

This module uses Pydantic Settings to manage all configuration values.
Settings are loaded from environment variables (defined in .env file).

All configurable parameters are defined here with sensible defaults.
"""

import os
from pydantic_settings import BaseSettings
from typing import Optional


class Settings(BaseSettings):
    """
    Application settings loaded from environment variables.

    Configuration is divided into sections:
    - Database: PostgreSQL connection
    - Sign-in: password accounts and access tokens
    - Anthropic: LLM API configuration
    - Agent: Agent behavior parameters
    - Session: Session management settings
    - Context: Context retrieval and storage settings
    - Server: HTTP server configuration
    """

    # ==========================================
    # DATABASE CONFIGURATION
    # ==========================================
    DATABASE_URL: str
    DB_CONNECT_TIMEOUT_SECONDS: int = 10
    # Echo SQL statements (with parameters) to the log. Never enable in
    # production: parameters include people's messages.
    DB_ECHO: bool = False
    STARTUP_DB_INIT_WAIT_SECONDS: int = 15

    # ==========================================
    # SIGN-IN (accounts live in this database)
    # ==========================================
    # Key that signs access tokens. Set a long random value in production.
    # Until it is set, the old SUPABASE_JWT_SECRET value is used as the key
    # (only the value: Supabase's service is no longer used).
    AUTH_JWT_SECRET: Optional[str] = None
    AUTH_ACCESS_TOKEN_TTL_SECONDS: int = 3600
    AUTH_REFRESH_TOKEN_TTL_DAYS: int = 60
    # Legacy: only read as a fallback signing key (see AUTH_JWT_SECRET).
    SUPABASE_JWT_SECRET: Optional[str] = None
    SUPABASE_URL: Optional[str] = None
    SUPABASE_ANON_KEY: Optional[str] = None
    SUPABASE_SERVICE_ROLE_KEY: Optional[str] = None
    # Where a partner invitation link points. The link is emailed to the partner
    # (see EMAIL below) and the app can share it too. Example values:
    # - Production web: https://your-frontend-domain.com
    # - Native deep link: thirdwheel://signup
    INVITE_REDIRECT_URL: Optional[str] = None

    # ==========================================
    # EMAIL (app/services/mail.py): partner invites, "you're connected"
    # notes and password-reset codes
    # ==========================================
    # off: nothing is sent and the app offers to share invite links instead.
    # capture: each email is written as a JSON file in MAIL_CAPTURE_DIR (tests, QA).
    # cloudflare: sent through Cloudflare's email service by MAIL_SENDER_COMMAND.
    MAIL_TRANSPORT: str = "off"
    # The sending address must be on a domain set up for Cloudflare Email Sending.
    MAIL_FROM_ADDRESS: Optional[str] = None
    MAIL_FROM_NAME: str = "Thirdwheel"
    MAIL_CLOUDFLARE_ACCOUNT_ID: Optional[str] = None
    # Runs the tw-mail program (send, confirm, confirmed) with the Cloudflare key in its own
    # environment, so the key never enters this server, e.g. "<credential wrapper> /path/to/tw-mail".
    MAIL_SENDER_COMMAND: Optional[str] = None
    MAIL_CAPTURE_DIR: Optional[str] = None
    # The web app's address, for links in emails.
    PUBLIC_APP_URL: Optional[str] = None

    # ==========================================
    # CONTEXT GRAPH (app/context_graph)
    # ==========================================
    CONTEXT_GRAPH_ENABLED: bool = True
    # Extract during a private session after this many new messages from the
    # person (joint sessions: twice as many partner messages), and at the end.
    CONTEXT_GRAPH_EXTRACT_EVERY: int = 6
    # How much of the guide's context the graph may use (characters).
    CONTEXT_GRAPH_PRIVATE_BUDGET_CHARS: int = 5600
    CONTEXT_GRAPH_JOINT_BUDGET_CHARS: int = 3200

    # ==========================================
    # DEMO MODE CONFIGURATION
    # ==========================================
    # Enable demo mode with mock LLM responses (no API calls)
    DEMO_MODE: bool = False

    # ==========================================
    # ANTHROPIC API CONFIGURATION
    # ==========================================
    # Optional in demo mode, required otherwise
    ANTHROPIC_API_KEY: Optional[str] = None

    # ==========================================
    # LLM CONFIGURATION
    # ==========================================
    # Model for the therapist's voice (private and joint replies, openers).
    # "anthropic" (default) or "openai_compatible" (e.g. a self-hosted model
    # behind an authenticated gateway). With openai_compatible every purpose uses
    # OPENAI_COMPAT_MODEL.
    LLM_PROVIDER: str = "anthropic"
    OPENAI_COMPAT_BASE_URL: Optional[str] = None
    OPENAI_COMPAT_API_KEY: Optional[str] = None
    OPENAI_COMPAT_MODEL: str = "qwen3.6:35b-a3b-bf16"
    OPENAI_COMPAT_CONTEXT_TOKENS: int = 16384
    OPENAI_COMPAT_MAX_OUTPUT_TOKENS: int = 2048
    # Structured (JSON) calls such as recaps and context-graph extraction can
    # need more room; a truncated JSON answer is useless.
    OPENAI_COMPAT_MAX_OUTPUT_TOKENS_JSON: int = 4096
    OPENAI_COMPAT_MAX_CONCURRENCY: int = 2
    OPENAI_COMPAT_REASONING_EFFORT: Optional[str] = "none"
    # With the Anthropic provider: if a call fails (outage, exhausted credits),
    # retry it on the OPENAI_COMPAT_* endpoint so people still get a reply.
    LLM_FALLBACK_TO_OPENAI_COMPAT: bool = False
    LLM_MODEL: str = "claude-opus-5-5"

    # Model for structured background work (session summaries, memory,
    # task extraction). Defaults to LLM_MODEL when unset.
    LLM_UTILITY_MODEL: Optional[str] = None

    # Model for the per-message crisis/risk classifier. Private replies are
    # held until it answers, so speed matters. On the labelled set in
    # evals/classifier_eval.py (2026-12-01) Haiku 5.5 matched Opus 5.5 on
    # recall (100%), had fewer false alarms (0% vs 5%) and half the latency
    # (0.8s vs 1.6s median). Re-run that eval before changing it.
    LLM_SAFETY_MODEL: Optional[str] = "claude-haiku-5-5"

    # Reasoning effort for therapist replies on models that support it.
    # "low" keeps time-to-first-word near one second on Opus-class models.
    LLM_THERAPIST_EFFORT: str = "low"

    # Ask the API to re-run a refused request on a fallback model where the
    # model supports server-side fallbacks.
    LLM_ENABLE_REFUSAL_FALLBACKS: bool = True

    # Legacy knob kept for env compatibility; current models do not accept
    # sampling parameters, so it is no longer sent.
    LLM_TEMPERATURE: float = 0.7

    # Maximum tokens to generate per response
    MAX_TOKENS: int = 1024

    # ==========================================
    # CONVERSATION RUNTIME
    # ==========================================
    # Short pause before a private reply so a burst of messages is answered once.
    PRIVATE_DEBOUNCE_SECONDS: float = 0.9
    PRIVATE_MAX_WAIT_SECONDS: float = 12.0
    # In joint sessions the facilitator waits a little longer and while a
    # partner is typing, so it does not talk over the couple.
    JOINT_DEBOUNCE_SECONDS: float = 3.0
    JOINT_MAX_WAIT_SECONDS: float = 25.0
    # Generate a welcome/continuity message when a session opens empty.
    SESSION_OPENERS_ENABLED: bool = True
    # End and summarize sessions nobody has touched for this long (people
    # often close the app instead of pressing End).
    SESSION_IDLE_END_MINUTES: int = 90
    # Idle sessions older than this are closed without generating a recap.
    SESSION_SUMMARY_MAX_AGE_DAYS: int = 14
    SESSION_SWEEPER_ENABLED: bool = True
    # Per-person message rate limit (messages per minute).
    MESSAGE_RATE_LIMIT_PER_MINUTE: int = 30

    # ==========================================
    # SAFETY
    # ==========================================
    SAFETY_CLASSIFIER_ENABLED: bool = True
    # How long a private reply is held (not shown) while the risk classifier
    # runs. If the classifier is slower, the keyword screen decides.
    SAFETY_HOLD_TIMEOUT_SECONDS: float = 6.0
    # Region used to pick crisis resources when the user's region is unknown.
    CRISIS_RESOURCES_REGION: str = "US"

    # ==========================================
    # AGENT CONFIGURATION
    # ==========================================
    # Maximum number of turns for multi-agent conversation
    MAX_AGENT_TURNS: int = 3

    # Maximum number of times joint agent can query each private agent per message
    MAX_PRIVATE_AGENT_QUERIES: int = 3

    # ==========================================
    # SESSION CONFIGURATION
    # ==========================================
    # Minutes of inactivity before session timeout
    SESSION_TIMEOUT_MINUTES: int = 30

    # Days before check-in approval auto-approves (0 = no auto-approval)
    CHECKIN_APPROVAL_TIMEOUT_DAYS: int = 7

    # ==========================================
    # CONTEXT CONFIGURATION
    # ==========================================
    # Maximum number of context entries to load per query (for MVP)
    # TODO: Replace with vector search when scaling
    MAX_CONTEXTS_PER_LOAD: int = 50

    # Secret level threshold for sharing in group sessions (0-10)
    # Only contexts with secret_level <= this value are shared
    SECRET_LEVEL_THRESHOLD: int = 5

    # Couples sessions must never directly reveal private context unless level is 0.
    # Hard-zero policy for the POC.
    COUPLES_MAX_SECRET_LEVEL: int = 0

    # ==========================================
    # SERVER CONFIGURATION
    # ==========================================
    HOST: str = "0.0.0.0"
    # Railway provides PORT env var dynamically
    PORT: int = int(os.getenv("PORT", 8000))
    ENVIRONMENT: str = "development"
    # Serve under a path prefix too, e.g. "/thirdwheel" when a shared tunnel
    # forwards https://host/thirdwheel/... unchanged. Routes still answer
    # without it (local health checks).
    BASE_PATH: str = ""
    # A built web app (Expo web export) to serve at "/" (optional).
    WEB_DIST_DIR: Optional[str] = None

    # Comma-separated list of allowed CORS origins for production
    ALLOWED_ORIGINS: str = "http://localhost:3000,http://localhost:8081"
    # Keep localhost web clients usable against Railway for POC testing.
    ALLOW_LOCALHOST_ORIGINS: bool = True

    # ==========================================
    # LOGGING CONFIGURATION
    # ==========================================
    LOG_LEVEL: str = "INFO"
    LOG_FORMAT: str = "json"  # "json" or "text"

    class Config:
        """Pydantic configuration"""
        env_file = ".env"
        case_sensitive = True
        extra = "ignore"

    @property
    def therapist_model(self) -> str:
        return self.LLM_MODEL

    @property
    def utility_model(self) -> str:
        return self.LLM_UTILITY_MODEL or self.LLM_MODEL

    @property
    def safety_model(self) -> str:
        return self.LLM_SAFETY_MODEL or self.utility_model


# Global settings instance
settings = Settings()
