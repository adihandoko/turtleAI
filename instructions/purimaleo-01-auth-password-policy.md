# Objective
Buat `PasswordPolicy` di package `internal/app/auth/` beserta unit test-nya (`password_test.go`) menggunakan TDD.

## Context
Proyek Go di workspace `/home/adi/Kerjaan/handoko/purimaleo-regex`. Saat ini logika hash password (bcrypt) dan pengecekan riwayat password tersebar di 6 lokasi di `internal/handlers/handlers.go`. Tahap ini hanya membuat `PasswordPolicy` yang terisolasi dan teruji sebelum handler dipindahkan.

## Allowed Files
- internal/app/auth/password.go
- internal/app/auth/password_test.go

## Constraints
- Ikuti konvensi di `AGENTS.md` bagian "Domain packages".
- Jangan mengubah `internal/handlers/handlers.go` pada tahap ini.
- Gunakan `golang.org/x/crypto/bcrypt` yang sudah ada di `go.mod`.
- Jangan hapus atau lemahkan test yang ada.

## Acceptance Criteria
- `PasswordPolicy` menyediakan fungsi hash, verifikasi password, dan penolakan password yang cocok dengan riwayat password lama.
- Semua unit test di `internal/app/auth/password_test.go` lulus.

## Testing Requirements
- Jalankan `go test ./internal/app/auth/...` dan pastikan hijau.
