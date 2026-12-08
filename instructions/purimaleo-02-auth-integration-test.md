# Objective
Tambahkan tes integrasi pengunci perilaku domain `auth` di `internal/handlers/integration_auth_test.go` tanpa mengubah kode produksi.

## Context
Proyek Go `/home/adi/Kerjaan/handoko/purimaleo-regex` sedang memindahkan domain `auth` dari `internal/handlers/handlers.go` ke `internal/app/auth/`. Sebelum memindahkan kode, perilaku lama harus dikunci oleh tes integrasi (sama seperti pola `internal/handlers/integration_setting_test.go`).

## Allowed Files
- internal/handlers/integration_auth_test.go

## Constraints
- Jangan ubah file produksi (`handlers.go` atau migrasi).
- Jangan ubah URL route atau perilaku lama.
- Jika menemukan bug lama, catat saja di ringkasan, jangan perbaiki diam-diam.

## Acceptance Criteria
- Tes mencakup: login admin & warga, logout, first-login password reset, ganti password warga (tolak password lama), reset password oleh admin, dan kelola admin (khusus super admin).
- Semua tes baru dan lama lulus.

## Testing Requirements
- Jalankan `make test-db` dan pastikan seluruh tes hijau.
