# Docker repository holding buch-ai-base, buch-ai-server and buch-ai-video-generator.
# Adopted into Terraform via the import block.
resource "google_artifact_registry_repository" "docker" {
  project       = var.gcp_project_id
  location      = var.gcp_region
  repository_id = "bai-buchai-p-gar-usea1-docker"
  format        = "DOCKER"

  cleanup_policy_dry_run = false

  # Keep only the newest version of each package; delete all older ones.
  cleanup_policies {
    id     = "keep-latest-1"
    action = "KEEP"
    most_recent_versions {
      keep_count = 1
    }
  }

  cleanup_policies {
    id     = "delete-older"
    action = "DELETE"
    condition {
      tag_state = "ANY"
    }
  }
}

import {
  to = google_artifact_registry_repository.docker
  id = "projects/${var.gcp_project_id}/locations/${var.gcp_region}/repositories/bai-buchai-p-gar-usea1-docker"
}
