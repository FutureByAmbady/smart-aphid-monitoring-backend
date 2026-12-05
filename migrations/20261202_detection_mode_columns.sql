-- Prepared for review only; do not apply until the production detections table
-- has been verified. Existing YOLO rows remain NULL in both new columns.
ALTER TABLE public.detections
    ADD COLUMN IF NOT EXISTS detection_mode text,
    ADD COLUMN IF NOT EXISTS unverified_candidate_count integer;

COMMENT ON COLUMN public.detections.detection_mode IS
    'Detection engine for newly processed records; OpenCV records are tagged opencv.';
COMMENT ON COLUMN public.detections.unverified_candidate_count IS
    'Count of purple/tiny OpenCV candidates; NULL for historical records.';
