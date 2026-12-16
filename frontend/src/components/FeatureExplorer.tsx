import { useState } from 'react'
import featureMetadata from '../data/feature_metadata.json'
import './FeatureExplorer.css'

type Feature = {
  feature_id: string
  name: string
  order: number
  group: string
  description: string | null
  formula: string | null
  unit: string | null
}

const features = [...(featureMetadata as Feature[])].sort((a, b) => a.order - b.order)
const categories = [...new Set(features.map((feature) => feature.group))]

function describeFeatureName(feature: Feature) {
  const suffix = feature.name.startsWith(`${feature.group}_`)
    ? feature.name.slice(feature.group.length + 1)
    : feature.name
  const category = `${feature.group} category`

  if (suffix === 'energy') return `an energy-labelled feature in the ${category}`
  if (suffix === 'Q') return `a Q-labelled feature in the ${category}`
  if (suffix === 't_mean') return `a mean-time feature in the ${category}`
  if (suffix === 'entropy') return `an entropy-labelled feature in the ${category}; its signal and estimator are not established`
  if (suffix === 'CCCT' || suffix === 'CVCT') return `a ${suffix}-labelled feature in the ${category}; the acronym is not defined in the current metadata`
  if (suffix === 'dV_devide_dt' || suffix === 'dI_devide_dt') return `a ${suffix}-labelled feature in the ${category}; the exact abbreviation and calculation are not documented`

  const statistic = suffix.match(/^(V|C|T)_(mean|std|skewness|kurtosis)$/)
  if (statistic) {
    const signal = { V: 'voltage', C: 'current', T: 'temperature' }[statistic[1] as 'V' | 'C' | 'T']
    const label = {
      mean: 'mean',
      std: 'standard-deviation',
      skewness: 'skewness',
      kurtosis: 'kurtosis',
    }[statistic[2] as 'mean' | 'std' | 'skewness' | 'kurtosis']
    return `a ${signal} ${label} feature in the ${category}`
  }

  return `the ${feature.name} feature in the ${category}`
}

export default function FeatureExplorer() {
  const [category, setCategory] = useState(categories[0] ?? '')
  const [selectedFeature, setSelectedFeature] = useState<Feature | null>(
    features.find((feature) => feature.group === categories[0]) ?? null,
  )
  const categoryFeatures = features.filter((feature) => feature.group === category)

  const selectCategory = (nextCategory: string) => {
    setCategory(nextCategory)
    setSelectedFeature(features.find((feature) => feature.group === nextCategory) ?? null)
  }

  return (
    <section className="feature-catalogue" aria-labelledby="feature-catalogue-title">
      <header className="catalogue-header">
        <div>
          <p className="catalogue-eyebrow">MODEL INPUTS / REFERENCE</p>
          <h2 id="feature-catalogue-title">Feature Catalogue</h2>
          <p>Handcrafted input features used by the VoltTwin CNN model.</p>
        </div>
        <span className="catalogue-total"><strong>{features.length}</strong> features</span>
      </header>

      <div className="catalogue-tabs" role="tablist" aria-label="Feature categories">
        {categories.map((item) => {
          const count = features.filter((feature) => feature.group === item).length
          const selected = category === item
          return (
            <button
              key={item}
              id={`catalogue-tab-${item}`}
              type="button"
              role="tab"
              aria-selected={selected}
              aria-controls="catalogue-category-panel"
              className={`catalogue-tab${selected ? ' selected' : ''}`}
              onClick={() => selectCategory(item)}
            >
              <span>{item}</span>
              <small>{count}</small>
            </button>
          )
        })}
      </div>

      <div
        id="catalogue-category-panel"
        className="catalogue-content"
        role="tabpanel"
        aria-labelledby={`catalogue-tab-${category}`}
      >
        <section className="catalogue-feature-list" aria-label={`${category} features`}>
          <div className="catalogue-section-heading">
            <div>
              <h3>{category} features</h3>
              <p>{categoryFeatures.length} inputs in this category</p>
            </div>
          </div>
          <div className="catalogue-feature-grid">
            {categoryFeatures.map((feature) => (
              <button
                key={feature.feature_id}
                type="button"
                className={`catalogue-feature${selectedFeature?.feature_id === feature.feature_id ? ' selected' : ''}`}
                aria-pressed={selectedFeature?.feature_id === feature.feature_id}
                onClick={() => setSelectedFeature(feature)}
              >
                <span>{feature.name}</span>
                <small>Input {feature.order}</small>
              </button>
            ))}
          </div>
        </section>

        <aside className="catalogue-details" aria-live="polite">
          {selectedFeature ? (
            <>
              <div className="catalogue-detail-heading">
                <span className="catalogue-category-badge">{selectedFeature.group}</span>
                <span className="catalogue-position">CNN input {selectedFeature.order} / {features.length}</span>
              </div>
              <h3>{selectedFeature.name}</h3>
              <dl>
                <div>
                  <dt>Category</dt>
                  <dd>{selectedFeature.group}</dd>
                </div>
                <div>
                  <dt>Description</dt>
                  <dd>
                    <span>Name-based interpretation: {describeFeatureName(selectedFeature)}.</span>
                    <small className="catalogue-description-note">Exact feature definition not documented.</small>
                  </dd>
                </div>
                <div>
                  <dt>Model Input</dt>
                  <dd>One of the 67 handcrafted inputs supplied to the VoltTwin CNN for SOH estimation.</dd>
                </div>
                <div>
                  <dt>Source</dt>
                  <dd>XJTU handcrafted feature catalogue</dd>
                </div>
              </dl>
              <p className="catalogue-provenance">
                Descriptions are cautious readings of feature names, not verified original benchmark definitions. Original formulas have not been recovered.
              </p>
            </>
          ) : (
            <p className="catalogue-empty">Select a feature to view its catalogue details.</p>
          )}
        </aside>
      </div>
    </section>
  )
}
