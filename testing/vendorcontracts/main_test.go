package vendorcontracts

import (
	"crypto/ed25519"
	"crypto/rand"
	"encoding/pem"
	"fmt"
	"os"
	"path/filepath"
	"testing"

	"golang.org/x/crypto/ssh"
)

func TestMain(m *testing.M) {
	os.Exit(runWithOwnHome(m))
}

func runWithOwnHome(m *testing.M) int {
	home, err := homeWithOllamaKey()
	defer os.RemoveAll(home)
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		return 1
	}
	return m.Run()
}

func homeWithOllamaKey() (string, error) {
	home, err := os.MkdirTemp("", "vendorcontracts-home-")
	if err != nil {
		return "", err
	}
	_, key, err := ed25519.GenerateKey(rand.Reader)
	if err != nil {
		return home, err
	}
	block, err := ssh.MarshalPrivateKey(key, "")
	if err != nil {
		return home, err
	}
	if err := os.Mkdir(filepath.Join(home, ".ollama"), 0o700); err != nil {
		return home, err
	}
	if err := os.WriteFile(filepath.Join(home, ".ollama", "id_ed25519"), pem.EncodeToMemory(block), 0o600); err != nil {
		return home, err
	}
	for _, variable := range []string{"HOME", "USERPROFILE"} {
		if err := os.Setenv(variable, home); err != nil {
			return home, err
		}
	}
	return home, nil
}
