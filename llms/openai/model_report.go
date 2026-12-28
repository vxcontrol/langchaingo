package openai

import (
	"context"
	"errors"
	"net/url"

	"github.com/vxcontrol/langchaingo/llms"
	"github.com/vxcontrol/langchaingo/llms/reasoning"
)

var errMissingModelReport = errors.New("model response lacks reasoning capabilities")

type vendorReport struct {
	thinks          *bool
	efforts         []string
	effortsReported bool
}

func (r vendorReport) reported() bool {
	return r.thinks != nil || r.effortsReported
}

func (o *LLM) vendorReport(ctx context.Context, model string) vendorReport {
	var lookup func(context.Context, string) (vendorReport, error)
	vendor := reasoning.HostVendor(o.host)
	switch vendor {
	case reasoning.VendorXAI:
		lookup = o.xaiReport
	case reasoning.VendorMoonshot:
		lookup = o.moonshotReport
	case reasoning.VendorMistral:
		lookup = o.mistralReport
	default:
		return vendorReport{}
	}
	if reasoning.DocumentedOn(model, vendor) {
		return vendorReport{}
	}
	return o.models.Get(ctx, model, func(ctx context.Context) (vendorReport, error) {
		return lookup(ctx, model)
	})
}

func (o *LLM) xaiReport(ctx context.Context, model string) (vendorReport, error) {
	var m struct {
		Capabilities struct {
			ReasoningEffort []string `json:"reasoning_effort"`
		} `json:"capabilities"`
	}
	if err := o.client.GetJSON(ctx, "/models/"+url.PathEscape(model), &m); err != nil {
		return vendorReport{}, err
	}
	if m.Capabilities.ReasoningEffort == nil {
		return vendorReport{}, errMissingModelReport
	}
	return vendorReport{efforts: m.Capabilities.ReasoningEffort, effortsReported: true}, nil
}

func (o *LLM) moonshotReport(ctx context.Context, model string) (vendorReport, error) {
	var list struct {
		Data []struct {
			ID                string `json:"id"`
			SupportsReasoning *bool  `json:"supports_reasoning"`
		} `json:"data"`
	}
	if err := o.client.GetJSON(ctx, "/models", &list); err != nil {
		return vendorReport{}, err
	}
	for _, m := range list.Data {
		if m.ID == model && m.SupportsReasoning != nil {
			return vendorReport{thinks: m.SupportsReasoning}, nil
		}
	}
	return vendorReport{}, errMissingModelReport
}

func (o *LLM) mistralReport(ctx context.Context, model string) (vendorReport, error) {
	var m struct {
		Capabilities struct {
			Reasoning *bool `json:"reasoning"`
		} `json:"capabilities"`
		ReasoningEfforts []string `json:"reasoning_efforts"`
	}
	if err := o.client.GetJSON(ctx, "/models/"+url.PathEscape(model), &m); err != nil {
		return vendorReport{}, err
	}
	if m.Capabilities.Reasoning == nil {
		return vendorReport{}, errMissingModelReport
	}
	return vendorReport{
		thinks:  m.Capabilities.Reasoning,
		efforts: m.ReasoningEfforts, effortsReported: *m.Capabilities.Reasoning && len(m.ReasoningEfforts) > 0,
	}, nil
}

type vendorRules struct {
	model  string
	vendor reasoning.Vendor
	lookup func() vendorReport
	asked  *vendorReport
}

func (r *vendorRules) report() vendorReport {
	if r == nil {
		return vendorReport{}
	}
	if r.asked == nil {
		report := r.lookup()
		r.asked = &report
	}
	return *r.asked
}

func (r *vendorRules) addInherited(warn *llms.Warnings) {
	if r.asked != nil && r.asked.reported() {
		warn.AddInheritedReported(r.model)
		return
	}
	warn.AddInherited(r.model)
}

func (r *vendorRules) thinks() (thinks, reported bool) {
	if r == nil || r.vendor != reasoning.VendorMoonshot && r.vendor != reasoning.VendorMistral {
		return false, false
	}
	if t := r.report().thinks; t != nil {
		return *t, true
	}
	return false, false
}

func (r *vendorRules) thinksNever() bool {
	thinks, reported := r.thinks()
	return reported && !thinks
}

func (r *vendorRules) mistralReasons() bool {
	if r == nil || r.vendor != reasoning.VendorMistral || reasoning.IsReasoningModel(r.model) {
		return false
	}
	thinks, _ := r.thinks()
	return thinks
}

func (r *vendorRules) efforts() ([]string, bool) {
	report := r.report()
	return report.efforts, report.effortsReported
}
