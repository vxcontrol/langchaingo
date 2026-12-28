package bedrock

import (
	"context"
	"errors"
	"strings"

	"github.com/vxcontrol/langchaingo/embeddings"

	"github.com/aws/aws-sdk-go-v2/service/bedrockruntime"
)

// Bedrock is the embedder used generate text embeddings through Amazon Bedrock.
type Bedrock struct {
	ModelID       string
	client        *bedrockruntime.Client
	StripNewLines bool
	BatchSize     int
}

// NewBedrock returns a new embeddings.Embedder that uses Amazon Bedrock to generate embeddings.
func NewBedrock(opts ...Option) (*Bedrock, error) {
	v, err := applyOptions(opts...)
	if err != nil {
		return nil, err
	}

	return v, nil
}

func getProvider(modelID string) string {
	return strings.Split(modelID, ".")[0]
}

// EmbedDocuments implements embeddings.Embedder
// and generates embeddings for the supplied texts.
func (b *Bedrock) EmbedDocuments(ctx context.Context, texts []string) ([][]float32, error) {
	provider := getProvider(b.ModelID)
	batchSize := b.BatchSize
	if provider == "cohere" && (batchSize < 1 || batchSize > cohereMaxTextsPerCall) {
		batchSize = cohereMaxTextsPerCall
	}
	batchedTexts := embeddings.BatchTexts(
		embeddings.MaybeRemoveNewLines(texts, b.StripNewLines),
		batchSize,
	)

	allEmbeds := make([][]float32, 0, len(texts))
	var embs [][]float32
	var err error

	for _, batch := range batchedTexts {
		switch provider {
		case "amazon":
			embs, err = FetchAmazonTextEmbeddings(ctx, b.client, b.ModelID, batch)
		case "cohere":
			embs, err = FetchCohereTextEmbeddings(ctx, b.client, b.ModelID, batch, CohereInputTypeText)
		default:
			err = errors.New("unsupported text embedding provider: " + provider)
		}

		if err != nil {
			return nil, err
		}
		if err := embeddings.CheckEmbeddings(embs, len(batch)); err != nil {
			return nil, err
		}
		allEmbeds = append(allEmbeds, embs...)
	}
	return allEmbeds, nil
}

// EmbedQuery implements embeddings.Embedder
// and generates an embedding for the supplied text.
func (b *Bedrock) EmbedQuery(ctx context.Context, text string) ([]float32, error) {
	var embs [][]float32
	var err error

	switch provider := getProvider(b.ModelID); provider {
	case "amazon":
		embs, err = FetchAmazonTextEmbeddings(ctx, b.client, b.ModelID, []string{text})
	case "cohere":
		embs, err = FetchCohereTextEmbeddings(ctx, b.client, b.ModelID, []string{text}, CohereInputTypeQuery)
	default:
		err = errors.New("unsupported text embedding provider: " + provider)
	}

	if err != nil {
		return nil, err
	}
	if len(embs) == 0 {
		return nil, embeddings.ErrNoEmbedding
	}

	return embs[0], nil
}

var _ embeddings.Embedder = &Bedrock{}
