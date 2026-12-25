import { useEffect, useId, useRef, useState } from 'react'
import { Check, ChevronDown } from 'lucide-react'

function SelectMenu({
  ariaLabel,
  className = '',
  compact = false,
  leadingIcon,
  onChange,
  options,
  value,
}) {
  const [open, setOpen] = useState(false)
  const [activeIndex, setActiveIndex] = useState(-1)
  const rootRef = useRef(null)
  const triggerRef = useRef(null)
  const listId = useId()
  const selectedIndex = Math.max(
    0,
    options.findIndex((option) => option.value === value),
  )
  const selectedOption = options[selectedIndex]

  useEffect(() => {
    if (!open) return undefined

    const closeOnOutsidePointer = (event) => {
      if (!rootRef.current?.contains(event.target)) setOpen(false)
    }

    document.addEventListener('pointerdown', closeOnOutsidePointer)
    return () => document.removeEventListener('pointerdown', closeOnOutsidePointer)
  }, [open])

  const showMenu = () => {
    setActiveIndex(selectedIndex)
    setOpen(true)
  }

  const choose = (option) => {
    onChange(option.value)
    setOpen(false)
    triggerRef.current?.focus()
  }

  const moveActive = (direction) => {
    setActiveIndex((current) => {
      const start = current < 0 ? selectedIndex : current
      return (start + direction + options.length) % options.length
    })
  }

  const handleKeyDown = (event) => {
    if (event.key === 'ArrowDown') {
      event.preventDefault()
      if (!open) showMenu()
      else moveActive(1)
    } else if (event.key === 'ArrowUp') {
      event.preventDefault()
      if (!open) showMenu()
      else moveActive(-1)
    } else if (event.key === 'Home' && open) {
      event.preventDefault()
      setActiveIndex(0)
    } else if (event.key === 'End' && open) {
      event.preventDefault()
      setActiveIndex(options.length - 1)
    } else if (event.key === 'Escape' && open) {
      event.preventDefault()
      setOpen(false)
    } else if (event.key === 'Tab') {
      setOpen(false)
    } else if (event.key === 'Enter' || event.key === ' ') {
      event.preventDefault()
      if (open && activeIndex >= 0) choose(options[activeIndex])
      else showMenu()
    }
  }

  return (
    <div
      className={`select-menu ${compact ? 'is-compact' : ''} ${className} ${open ? 'is-open' : ''}`}
      ref={rootRef}
    >
      <button
        ref={triggerRef}
        className="select-trigger"
        type="button"
        role="combobox"
        aria-label={ariaLabel}
        aria-haspopup="listbox"
        aria-expanded={open}
        aria-controls={open ? listId : undefined}
        aria-activedescendant={open && activeIndex >= 0 ? `${listId}-option-${activeIndex}` : undefined}
        onClick={() => (open ? setOpen(false) : showMenu())}
        onKeyDown={handleKeyDown}
      >
        {leadingIcon && <span className="select-leading-icon">{leadingIcon}</span>}
        <span className="select-trigger-copy">
          <span className="select-trigger-label">{selectedOption?.label ?? value}</span>
          {!compact && selectedOption?.description && (
            <span className="select-trigger-description">{selectedOption.description}</span>
          )}
        </span>
        <ChevronDown className="select-chevron" size={compact ? 13 : 15} aria-hidden="true" />
      </button>

      {open && (
        <div className="select-popover glass-panel">
          <div className="select-popover-heading">{ariaLabel}</div>
          <div className="select-options" id={listId} role="listbox" aria-label={ariaLabel}>
            {options.map((option, index) => {
              const isSelected = option.value === value
              const isActive = index === activeIndex
              return (
                <div
                  className={`select-option ${isSelected ? 'is-selected' : ''} ${isActive ? 'is-active' : ''}`}
                  id={`${listId}-option-${index}`}
                  key={option.value}
                  role="option"
                  aria-selected={isSelected}
                  onMouseEnter={() => setActiveIndex(index)}
                  onMouseDown={(event) => event.preventDefault()}
                  onClick={() => choose(option)}
                >
                  {option.icon && <span className="select-option-icon">{option.icon}</span>}
                  <span className="select-option-copy">
                    <strong>{option.label}</strong>
                    {option.description && <small>{option.description}</small>}
                  </span>
                  {isSelected && <Check className="select-option-check" size={15} />}
                </div>
              )
            })}
          </div>
        </div>
      )}
    </div>
  )
}

export default SelectMenu
