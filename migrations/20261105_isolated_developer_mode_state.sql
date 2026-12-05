-- Isolated Developer Mode state, not a replacement device registry.
-- NULL means unconfirmed. Never default a newly provisioned Pi to OFF.
CREATE TABLE public.device_developer_mode (
    device_id text PRIMARY KEY CHECK (length(btrim(device_id)) BETWEEN 1 AND 128),
    developer_mode boolean,
    updated_at timestamptz NOT NULL DEFAULT now()
);
ALTER TABLE public.device_developer_mode ENABLE ROW LEVEL SECURITY;
REVOKE ALL ON TABLE public.device_developer_mode FROM PUBLIC, anon, authenticated, service_role;
GRANT SELECT ON TABLE public.device_developer_mode TO service_role;
GRANT UPDATE (developer_mode, updated_at) ON TABLE public.device_developer_mode TO service_role;
-- No anon/authenticated policies: only the backend service role can read/write.
-- Device identities below come from the existing backend DEVELOPER_PI_CONFIG.
INSERT INTO public.device_developer_mode (device_id, developer_mode) VALUES
    ('PI5-001', NULL);
