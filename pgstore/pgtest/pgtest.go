// Package pgtest provides PostgreSQL databases for pgstore's tests and evaluation.
//
// If PGSTORE_DSN is set, it is used as is (the role needs CREATE on the database). Otherwise a
// throwaway cluster is created with initdb and pg_ctl from PATH, listening on 127.0.0.1 only with
// trust authentication, fsync off, and removed on Stop.
package pgtest

import (
	"context"
	"crypto/rand"
	"encoding/hex"
	"errors"
	"fmt"
	"net"
	"os"
	"os/exec"
	"path/filepath"
	"strings"

	"github.com/jackc/pgx/v5"
	"github.com/jackc/pgx/v5/pgxpool"
)

// Server is a running PostgreSQL to create isolated schemas in.
type Server struct {
	DSN     string
	dataDir string
	pgCtl   string
}

// ErrNoPostgres means neither PGSTORE_DSN nor initdb/pg_ctl on PATH is available.
var ErrNoPostgres = errors.New("pgtest: set PGSTORE_DSN or put initdb and pg_ctl on PATH")

// Start returns a server from PGSTORE_DSN or a fresh throwaway cluster.
func Start() (*Server, error) {
	if dsn := os.Getenv("PGSTORE_DSN"); dsn != "" {
		return &Server{DSN: dsn}, nil
	}
	initdb, err1 := exec.LookPath("initdb")
	pgCtl, err2 := exec.LookPath("pg_ctl")
	if err1 != nil || err2 != nil {
		return nil, ErrNoPostgres
	}
	dir, err := os.MkdirTemp("", "pgstore-cluster-")
	if err != nil {
		return nil, err
	}
	data := filepath.Join(dir, "data")
	cmd := exec.Command(initdb, "-D", data, "-U", "pledgemem", "--auth=trust", "-E", "UTF8", "--no-locale", "--no-sync")
	if out, err := cmd.CombinedOutput(); err != nil {
		os.RemoveAll(dir)
		return nil, fmt.Errorf("initdb: %v\n%s", err, out)
	}
	port, err := freePort()
	if err != nil {
		os.RemoveAll(dir)
		return nil, err
	}
	opts := fmt.Sprintf("-c listen_addresses=127.0.0.1 -p %d -c unix_socket_directories='' -c fsync=off -c synchronous_commit=off -c full_page_writes=off", port)
	cmd = exec.Command(pgCtl, "-D", data, "-o", opts, "-l", filepath.Join(dir, "postgres.log"), "-w", "-t", "60", "start")
	if out, err := cmd.CombinedOutput(); err != nil {
		log, _ := os.ReadFile(filepath.Join(dir, "postgres.log"))
		os.RemoveAll(dir)
		return nil, fmt.Errorf("pg_ctl start: %v\n%s\n%s", err, out, log)
	}
	return &Server{DSN: fmt.Sprintf("postgres://pledgemem@127.0.0.1:%d/postgres?sslmode=disable", port), dataDir: dir, pgCtl: pgCtl}, nil
}

// Stop shuts a throwaway cluster down and deletes it. It does nothing for PGSTORE_DSN.
func (s *Server) Stop() {
	if s.dataDir == "" {
		return
	}
	exec.Command(s.pgCtl, "-D", filepath.Join(s.dataDir, "data"), "-m", "immediate", "-w", "stop").Run()
	os.RemoveAll(s.dataDir)
}

// Schema creates a fresh schema and returns a pool whose search_path is set to it, plus a cleanup
// function that closes the pool and drops the schema.
func (s *Server) Schema(ctx context.Context) (*pgxpool.Pool, func(), error) {
	var b [6]byte
	if _, err := rand.Read(b[:]); err != nil {
		return nil, nil, err
	}
	name := "pm_" + hex.EncodeToString(b[:])
	admin, err := pgx.Connect(ctx, s.DSN)
	if err != nil {
		return nil, nil, err
	}
	defer admin.Close(ctx)
	if _, err := admin.Exec(ctx, "CREATE SCHEMA "+name); err != nil {
		return nil, nil, err
	}
	cfg, err := pgxpool.ParseConfig(s.DSN)
	if err != nil {
		return nil, nil, err
	}
	cfg.ConnConfig.RuntimeParams["search_path"] = name
	pool, err := pgxpool.NewWithConfig(ctx, cfg)
	if err != nil {
		return nil, nil, err
	}
	cleanup := func() {
		pool.Close()
		if c, err := pgx.Connect(context.Background(), s.DSN); err == nil {
			c.Exec(context.Background(), "DROP SCHEMA "+name+" CASCADE")
			c.Close(context.Background())
		}
	}
	return pool, cleanup, nil
}

// Version returns the server's version string.
func (s *Server) Version(ctx context.Context) (string, error) {
	c, err := pgx.Connect(ctx, s.DSN)
	if err != nil {
		return "", err
	}
	defer c.Close(ctx)
	var v string
	err = c.QueryRow(ctx, "SHOW server_version").Scan(&v)
	return strings.TrimSpace(v), err
}

func freePort() (int, error) {
	l, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		return 0, err
	}
	defer l.Close()
	return l.Addr().(*net.TCPAddr).Port, nil
}
