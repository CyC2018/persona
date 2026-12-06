package assistantwire

const (
	RouteAiSearchModels = "GET /api/v1/assistant/ai-search/models"
	RouteAiSearch       = "POST /api/v1/assistant/ai-search"
)

func init() {
	Routes = append(Routes, RouteAiSearchModels, RouteAiSearch)
}
