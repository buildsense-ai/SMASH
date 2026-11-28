package guard

import (
	"encoding/json"
	"math"
	"math/big"
	"regexp"
	"strconv"
	"strings"
	"unicode"
)

var intLike = regexp.MustCompile(`^-?[0-9]+(\.0+)?$`)

// Norm normalizes a tool-call argument value for matching against record text, as the harness's
// bench.norm does: booleans become "true"/"false", integral numbers lose their fraction, strings
// are trimmed of whitespace and quotes and lowercased, and an integer-looking string becomes the
// integer float64 parsing gives it. ok is false for a missing (nil) value.
//
// Numbers decoded with json.Decoder.UseNumber arrive as json.Number and keep the int/float
// distinction Python's json module makes.
func Norm(v any) (string, bool) {
	switch x := v.(type) {
	case nil:
		return "", false
	case bool:
		if x {
			return "true", true
		}
		return "false", true
	case json.Number:
		s := string(x)
		if !strings.ContainsAny(s, ".eE") {
			if n, ok := new(big.Int).SetString(s, 10); ok {
				return n.String(), true
			}
		}
		f, err := strconv.ParseFloat(s, 64)
		if err != nil {
			return pyStrNorm(s), true
		}
		return pyFloat(f), true
	case float64:
		return pyFloat(x), true
	case float32:
		return pyFloat(float64(x)), true
	case int:
		return strconv.Itoa(x), true
	case int64:
		return strconv.FormatInt(x, 10), true
	case string:
		return pyStrNorm(x), true
	default:
		b, _ := json.Marshal(x)
		return pyStrNorm(string(b)), true
	}
}

func pyStrNorm(s string) string {
	s = strings.TrimFunc(s, unicode.IsSpace)
	s = strings.Trim(s, "\"'")
	s = strings.TrimFunc(s, unicode.IsSpace)
	s = strings.ToLower(s)
	if intLike.MatchString(s) {
		f, err := strconv.ParseFloat(s, 64)
		if err == nil {
			return intOf(f)
		}
	}
	return s
}

// pyFloat formats like Python: str(int(v)) when integral, repr(float) otherwise.
func pyFloat(f float64) string {
	if f == math.Trunc(f) && !math.IsInf(f, 0) {
		return intOf(f)
	}
	if math.IsNaN(f) {
		return "nan"
	}
	if math.IsInf(f, 1) {
		return "inf"
	}
	if math.IsInf(f, -1) {
		return "-inf"
	}
	exp := math.Floor(math.Log10(math.Abs(f)))
	if exp < -4 || exp >= 16 {
		s := strconv.FormatFloat(f, 'e', -1, 64) // 1.5e-05; Python writes 1.5e-05 too
		return s
	}
	return strconv.FormatFloat(f, 'f', -1, 64)
}

func intOf(f float64) string {
	n, _ := new(big.Float).SetFloat64(f).Int(nil)
	return n.String()
}
