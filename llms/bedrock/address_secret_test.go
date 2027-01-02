package bedrock_test

import (
	"context"
	"errors"
	"fmt"
	"net/http"
	"net/url"
	"testing"

	"github.com/aws/aws-sdk-go-v2/aws"
	"github.com/aws/aws-sdk-go-v2/credentials"
	"github.com/aws/aws-sdk-go-v2/service/bedrockruntime"
	smithyhttp "github.com/aws/smithy-go/transport/http"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/vxcontrol/langchaingo/llms"
	"github.com/vxcontrol/langchaingo/llms/bedrock"
	"github.com/vxcontrol/langchaingo/llms/streaming"
)

func TestNoFailedRequestShowsTheSecretsOfItsAddress(t *testing.T) {
	t.Parallel()

	const model = "anthropic.claude-3-5-sonnet-20240620-v1:0"
	client := bedrockruntime.New(bedrockruntime.Options{
		Region: "us-east-1", Credentials: credentials.NewStaticCredentialsProvider("unit", "test", ""), Retryer: aws.NopRetryer{},
		HTTPClient: smithyhttp.ClientDoFunc(func(*http.Request) (*http.Response, error) {
			return nil, fmt.Errorf("no token: %w", &url.Error{Op: "Post", URL: "https://auth.test/token?client_secret=secret", Err: errors.New("connection refused")})
		}),
	})
	for _, api := range [][]bedrock.Option{nil, {bedrock.WithConverseAPI()}} {
		llm, err := bedrock.New(append(api, bedrock.WithClient(client), bedrock.WithModel(model))...)
		require.NoError(t, err)
		for _, opts := range [][]llms.CallOption{nil, {llms.WithStreamingFunc(func(context.Context, streaming.Chunk) error { return nil })}} {
			_, err = llms.GenerateFromSinglePrompt(t.Context(), llm, "hi", opts...)
			require.ErrorContains(t, err, "connection refused")
			assert.NotContains(t, err.Error(), "secret")
		}
	}
}
