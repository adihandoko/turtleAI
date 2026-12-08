# Objective
Pindahkan handler, service, dan repository domain `auth` dari `internal/handlers/handlers.go` ke `internal/app/auth/`, lalu sambungkan di `internal/handlers/domains.go`.

## Context
Tahap 2 dari refactor `001-pecah-handlers-ke-app.md`. Handler yang dipindah: `LoginPage`, `Login`, `Logout`, `AdminUsers`, `CreateAdminUser`, `UpdateAdminUser`, `DeleteAdminUser`, `SetResidentPassword`, `FirstLoginPasswordPage`, `FirstLoginPasswordReset`, `ChangeResidentPassword`.

## Allowed Files
- internal/app/auth/
- internal/handlers/domains.go
- internal/handlers/handlers.go

## Constraints
- Ikuti aturan di `AGENTS.md` bagian "Domain packages" (entity, form, repository, service, handler).
- Semua operasi `bcrypt` dan riwayat password harus lewat `PasswordPolicy` di `internal/app/auth/`.
- URL route dan template HTML tidak boleh berubah.
- Jangan sentuh tabel `fee_rates` atau file migrasi.

## Acceptance Criteria
- Tidak ada lagi import `bcrypt` di `internal/handlers/handlers.go`.
- Semua tes di `internal/app/auth/...` dan `make test-db` hijau.

## Testing Requirements
- Jalankan `go test ./internal/app/auth/...` dan `make test-db`.
